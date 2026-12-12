#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/nav/pathfinder.hpp"
#include "gen_crowds/nav/prep.hpp"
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

void test_convex_nav_surface_bvh_clearances_and_constraints() {
    using gen_crowds::nav::BottleneckData;
    using gen_crowds::nav::PolygonInput;
    using gen_crowds::nav::PortalGeometryMode;

    // Build a 1.20 m corridor from two adjacent quads sharing internal edge (4,0)-(4,1.2)
    // plus an open room [8, 12] x [-2, 3.2] attached on the right to verify internal edge/vertex clearances.
    NavMesh mesh;
    const std::vector<Vec3> verts = {
        {0.0, 0.0, 0.0},   // 0
        {4.0, 0.0, 0.0},   // 1
        {4.0, 1.2, 0.0},   // 2
        {0.0, 1.2, 0.0},   // 3
        {8.0, 0.0, 0.0},   // 4
        {8.0, 1.2, 0.0},   // 5
    };
    const std::vector<PolygonInput> polys = {
        {{0, 1, 2, 3}, "corridor", 1.2},
        {{1, 4, 5, 2}, "corridor", 1.2},
    };
    mesh.add_convex_surface("hall", verts, polys);

    const auto& surf = mesh.surface(0);
    check(surf.polygons.size() == 2, "corridor stores 2 convex quads");
    check(surf.boundary_edges.size() == 6, "2 adjacent quads have 6 boundary edges");
    check(surf.polygons[0].area_tag == "corridor", "polygon area_tag preserved");
    check(near(surf.polygons[0].traversal_cost, 1.2), "polygon traversal_cost preserved");
    check(near(surf.polygons[0].slope_deg, 0.0, 1e-6), "flat polygon slope is 0 deg");

    // Shared edge (1 -> 2) in poly 0 has neighbor 1 and midpoint (4.0, 0.6) with clearance 0.60 m.
    bool found_shared = false;
    for (std::size_t e = 0; e < surf.polygons[0].neighbors.size(); ++e) {
        if (surf.polygons[0].neighbors[e] == 1) {
            found_shared = true;
            check(near(surf.polygons[0].edge_clearances_m[e], 0.6, 1e-6), "shared corridor edge midpoint clearance is 0.60 m");
        } else {
            check(near(surf.polygons[0].edge_clearances_m[e], 0.0, 1e-9), "boundary edge clearance is 0");
        }
    }
    check(found_shared, "shared neighbor edge discovered");

    // Interior vertex clearance check on a 2x2 grid of quads (center vertex at (5,5) in [0,10]x[0,10]).
    NavMesh grid_mesh;
    grid_mesh.add_convex_surface(
        "grid",
        {
            {0.0, 0.0, 0.0}, {5.0, 0.0, 0.0}, {10.0, 0.0, 0.0},
            {0.0, 5.0, 0.0}, {5.0, 5.0, 0.0}, {10.0, 5.0, 0.0},
            {0.0, 10.0, 0.0}, {5.0, 10.0, 0.0}, {10.0, 10.0, 0.0},
        },
        {
            {{0, 1, 4, 3}, "walkable", 1.0},
            {{1, 2, 5, 4}, "walkable", 1.0},
            {{3, 4, 7, 6}, "walkable", 1.0},
            {{4, 5, 8, 7}, "walkable", 1.0},
        }
    );
    check(near(grid_mesh.surface(0).vertex_clearances_m[4], 5.0, 1e-6), "center interior vertex clearance is 5.0 m");
    check(near(grid_mesh.surface(0).vertex_clearances_m[0], 0.0, 1e-9), "corner boundary vertex clearance is 0.0 m");

    // BVH-vs-brute-force clearance equivalence on a 4-quad island surface ([0,12]x[0,10] minus [4,8]x[3,7]).
    NavMesh island_mesh;
    island_mesh.add_convex_surface(
        "island_floor",
        {
            {0.0, 0.0, 0.0}, {12.0, 0.0, 0.0}, {12.0, 10.0, 0.0}, {0.0, 10.0, 0.0},
            {4.0, 3.0, 0.0}, {8.0, 3.0, 0.0}, {8.0, 7.0, 0.0}, {4.0, 7.0, 0.0},
            {4.0, 0.0, 0.0}, {8.0, 0.0, 0.0}, {12.0, 3.0, 0.0}, {12.0, 7.0, 0.0},
            {8.0, 10.0, 0.0}, {4.0, 10.0, 0.0}, {0.0, 7.0, 0.0}, {0.0, 3.0, 0.0},
        },
        {
            {{0, 8, 4, 15}, "walkable", 1.0},
            {{8, 9, 5, 4}, "walkable", 1.0},
            {{9, 1, 10, 5}, "walkable", 1.0},
            {{5, 10, 11, 6}, "walkable", 1.0},
            {{6, 11, 2, 12}, "walkable", 1.0},
            {{7, 6, 12, 13}, "walkable", 1.0},
            {{14, 7, 13, 3}, "walkable", 1.0},
            {{15, 4, 7, 14}, "walkable", 1.0},
        }
    );
    const auto& island_surf = island_mesh.surface(0);
    const std::vector<Vec3> probes = {
        {2.0, 5.0, 0.0},
        {6.0, 1.5, 0.0},
        {6.0, 5.0, 0.0},   // inside island hole!
        {10.5, 8.5, 0.0},
        {-2.0, 4.0, 0.0},  // outside outer wall
    };
    for (const auto& pt : probes) {
        const auto clr = gen_crowds::nav::query_clearance(island_mesh, pt, "island_floor");
        double brute = std::numeric_limits<double>::infinity();
        for (const auto& edge : island_surf.boundary_edges) {
            brute = std::min(brute, gen_crowds::math::point_segment_distance_2d(pt.xy(), edge.a.xy(), edge.b.xy()));
        }
        check(near(std::abs(clr.signed_clearance_m), brute, 1e-9), "BVH clearance matches brute-force edge scan");
    }
    check(!gen_crowds::nav::query_clearance(island_mesh, {6.0, 5.0, 0.0}, "island_floor").inside, "center of island hole is outside");
    check(gen_crowds::nav::locate_surface(island_mesh, {2.0, 5.0, 0.0}, "island_floor").polygon_index == 7, "polygon_index identifies containing quad");
    check(gen_crowds::nav::segment_clearance(island_mesh, {2.0, 5.0, 0.0}, {10.0, 5.0, 0.0}, "island_floor") <= 0.0, "segment crossing island hole reports non-positive clearance");

    // Bottleneck registration and validation.
    BottleneckData bn;
    bn.id = "door_1";
    bn.surface_id = "hall";
    bn.kind = "doorway";
    bn.cross_section = {Vec3{4.0, 0.0, 0.0}, Vec3{4.0, 1.2, 0.0}};
    bn.width_m = 1.2;
    bn.lane_capacity = 1;
    bn.has_staging_points = true;
    bn.staging_points = {Vec3{3.0, 0.6, 0.0}, Vec3{5.0, 0.6, 0.0}};
    mesh.add_bottleneck(bn);
    check(mesh.bottleneck_count() == 1, "bottleneck registered");

    // Reject concave polygon.
    bool threw_concave = false;
    try {
        NavMesh m;
        m.add_convex_surface(
            "concave",
            {{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {2, 1, 0}, {0, 4, 0}},
            {{{0, 1, 2, 3, 4}, "walkable", 1.0}}
        );
    } catch (const std::invalid_argument&) {
        threw_concave = true;
    }
    check(threw_concave, "concave polygon rejected");

    // Reject non-manifold edge (3 triangles sharing edge 0-1).
    bool threw_nonmanifold = false;
    try {
        NavMesh m;
        m.add_surface(
            "nonmanifold",
            {{0, 0, 0}, {2, 0, 0}, {1, 2, 0}, {1, -2, 0}, {1, 3, 1}},
            {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}}
        );
    } catch (const std::invalid_argument&) {
        threw_nonmanifold = true;
    }
    check(threw_nonmanifold, "non-manifold edge rejected");

    // Reject XY-overlapping polygons within one ConvexNavSurface (ADR-0001).
    bool threw_overlap = false;
    try {
        NavMesh m;
        m.add_convex_surface(
            "stacked_in_one",
            {
                {0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {0, 4, 0},
                {1, 1, 3}, {5, 1, 3}, {5, 5, 3}, {1, 5, 3},
            },
            {{{0, 1, 2, 3}, "walkable", 1.0}, {{4, 5, 6, 7}, "walkable", 1.0}}
        );
    } catch (const std::invalid_argument&) {
        threw_overlap = true;
    }
    check(threw_overlap, "XY-overlapping polygons in one surface rejected");

    // Reject Portal connecting identical surfaces (ADR-0002).
    bool threw_same_surface_portal = false;
    try {
        PortalData bad_p;
        bad_p.id = "self_portal";
        bad_p.from_surface_id = "hall";
        bad_p.to_surface_id = "hall";
        bad_p.from_point = {3.0, 0.6, 0.0};
        bad_p.to_point = {5.0, 0.6, 0.0};
        mesh.add_portal(bad_p);
    } catch (const std::invalid_argument&) {
        threw_same_surface_portal = true;
    }
    check(threw_same_surface_portal, "same-surface portal rejected");

    // Verify OnMeshSeam portal uses true surface BVH rather than synthetic bridge clearance.
    auto seam_mesh = std::make_shared<NavMesh>();
    seam_mesh->add_convex_surface(
        "left_room",
        {{0, 0, 0}, {5, 0, 0}, {5, 4, 0}, {0, 4, 0}},
        {{{0, 1, 2, 3}, "walkable", 1.0}}
    );
    seam_mesh->add_convex_surface(
        "right_room",
        {{5, 0, 0}, {10, 0, 0}, {10, 4, 0}, {5, 4, 0}},
        {{{0, 1, 2, 3}, "walkable", 1.0}}
    );
    PortalData seam_p;
    seam_p.id = "seam_door";
    seam_p.kind = "flat-link";
    seam_p.geometry_mode = PortalGeometryMode::OnMeshSeam;
    seam_p.from_surface_id = "left_room";
    seam_p.to_surface_id = "right_room";
    seam_p.from_point = {4.5, 2.0, 0.0};
    seam_p.to_point = {5.5, 2.0, 0.0};
    seam_p.width_m = 4.0;
    seam_mesh->add_portal(seam_p);

    gen_crowds::sim::AgentState st;
    st.id = "a0";
    st.position = {4.8, 0.5, 0.0};
    st.surface_id = "left_room";
    st.active_portal_id = "seam_door";
    gen_crowds::sim::AgentParams pr;
    gen_crowds::sim::WorldStepper seam_stepper(seam_mesh, {st}, {pr});
    // Near x=4.8, y=0.5 on left_room [0,5]x[0,4]: nearest boundary edge is x=5.0 at distance 0.2 m,
    // NOT synthetic bridge width/2 - lateral_offset = 2.0 - 1.5 = 0.5 m.
    check(near(seam_stepper.states()[0].wall_clearance_m, 0.2, 1e-6), "OnMeshSeam uses surface BVH clearance");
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

    // PowerLaw and Orca kernels construct cleanly and expose planning_radius_m in NeighborInfo
    {
        AgentState a_same = a;
        AgentState b_same = a;
        b_same.id = "b_same";
        b_same.position = {5.5, 4.0, 0.0};
        AgentParams pb = pa;
        pb.planning_radius_m = 0.42;
        WorldStepper pl_stepper(mesh, {a_same, b_same}, {pa, pb}, SteeringKind::PowerLaw, 1.75);
        WorldStepper orca_stepper(mesh, {a_same, b_same}, {pa, pb}, SteeringKind::Orca, 1.75);
        const auto nbs = pl_stepper.query_neighbors(0, 6.0);
        check(nbs.size() == 1 && near(nbs[0].planning_radius_m, 0.42, 1e-9), "NeighborInfo carries planning_radius_m");
        check(orca_stepper.steering_kind() == SteeringKind::Orca, "Orca stepper initialized");
    }
}

}  // namespace

void test_prep_bakers_and_bottlenecks() {
    using gen_crowds::math::Vec2;
    using gen_crowds::nav::PrepConfig;
    using gen_crowds::nav::bake_from_polygons;
    using gen_crowds::nav::bake_from_triangles;
    using gen_crowds::nav::detect_bottlenecks;

    // 1. Multi-patch unwelded floor with duplicate triangles + T-junction seam.
    // Patch A: [0, 6] x [0, 6] as 2 triangles (one long edge at x=6 from y=0 to y=6).
    // Patch B: [6, 12] x [0, 3] and [6, 12] x [3, 6] with split vertex (6, 3, 0) -> T-junction!
    std::vector<Vec3> raw_verts = {
        // Patch A
        {0.0, 0.0, 0.0}, {6.0, 0.0, 0.0}, {6.0, 6.0, 0.0}, {0.0, 6.0, 0.0},
        // Patch B1 (duplicated seam vertices within 1e-5 m)
        {6.00001, 0.0, 0.0}, {12.0, 0.0, 0.0}, {12.0, 3.0, 0.0}, {6.0, 3.0, 0.0},
        // Patch B2
        {6.0, 3.0, 0.0}, {12.0, 3.0, 0.0}, {12.0, 6.0, 0.0}, {6.00001, 6.0, 0.0},
    };
    std::vector<TriangleIndices> raw_tris = {
        {0, 1, 2}, {0, 2, 3},
        {0, 1, 2},  // duplicate triangle!
        {4, 5, 6}, {4, 6, 7},
        {8, 9, 10}, {8, 10, 11},
        {0, 1, 1},  // degenerate triangle!
    };
    const auto welded_batch = bake_from_triangles("courtyard", raw_verts, raw_tris);
    check(welded_batch.surfaces.size() == 1, "coplanar stitched multi-patch produces 1 surface");
    check(welded_batch.report.duplicate_triangles_dropped == 1, "duplicate triangle dropped");
    check(welded_batch.report.dropped_degenerate_triangles == 1, "degenerate triangle dropped");
    check(welded_batch.report.t_junction_splits >= 1, "T-junction seam split");
    check(welded_batch.surfaces[0].polygons.size() < 6, "Hertel-Mehlhorn compressed triangle count");

    NavMesh baked_mesh;
    baked_mesh.add_convex_surface(
        welded_batch.surfaces[0].surface_id,
        welded_batch.surfaces[0].vertices,
        welded_batch.surfaces[0].polygons
    );
    // Point right on the former T-junction seam (6.0, 3.0) must be interior with 3.0 m clearance to y=0 / y=6!
    const auto seam_clr = gen_crowds::nav::query_clearance(baked_mesh, {6.0, 3.0, 0.0}, "courtyard");
    check(seam_clr.inside, "T-junction seam midpoint is inside stitched surface");
    check(near(seam_clr.signed_clearance_m, 3.0, 1e-4), "no false interior boundary along T-junction seam");

    // 2. Vertically stacked overlapping floors at z = 0.0 and z = 3.0 split into 2 distinct 2.5D surfaces.
    std::vector<Vec3> stacked_verts = {
        {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {10.0, 8.0, 0.0}, {0.0, 8.0, 0.0},
        {0.0, 0.0, 3.0}, {10.0, 0.0, 3.0}, {10.0, 8.0, 3.0}, {0.0, 8.0, 3.0},
    };
    std::vector<TriangleIndices> stacked_tris = {
        {0, 1, 2}, {0, 2, 3},
        {4, 5, 6}, {4, 6, 7},
    };
    const auto stacked_batch = bake_from_triangles("building", stacked_verts, stacked_tris);
    check(stacked_batch.surfaces.size() == 2, "stacked floors split into 2 distinct 2.5D surfaces");
    NavMesh stacked_mesh;
    for (const auto& s : stacked_batch.surfaces) {
        stacked_mesh.add_convex_surface(s.surface_id, s.vertices, s.polygons);
    }
    const auto lower_loc = gen_crowds::nav::locate_surface(stacked_mesh, {5.0, 4.0, 0.1});
    const auto upper_loc = gen_crowds::nav::locate_surface(stacked_mesh, {5.0, 4.0, 2.9});
    check(lower_loc.on_surface && upper_loc.on_surface, "both stacked levels query cleanly");
    check(lower_loc.surface_id != upper_loc.surface_id, "stacked levels have distinct surface ids");
    check(near(lower_loc.elevation_z, 0.0, 1e-6) && near(upper_loc.elevation_z, 3.0, 1e-6), "elevations preserved");

    // 3. Rectangular floor [0,12]x[0,10] with interior island hole [4,8]x[3,7] via earcut.hpp.
    const std::vector<Vec2> ext = {{0.0, 0.0}, {12.0, 0.0}, {12.0, 10.0}, {0.0, 10.0}};
    const std::vector<std::vector<Vec2>> holes = {{{4.0, 3.0}, {8.0, 3.0}, {8.0, 7.0}, {4.0, 7.0}}};
    const auto island_batch = bake_from_polygons("plaza_island", ext, holes, 0.0);
    check(island_batch.surfaces.size() == 1, "island baker produces 1 surface");
    check(island_batch.surfaces[0].polygons.size() <= 6, "island triangles merged into compact convex polygons");

    NavMesh island_mesh;
    island_mesh.add_convex_surface(
        island_batch.surfaces[0].surface_id,
        island_batch.surfaces[0].vertices,
        island_batch.surfaces[0].polygons
    );
    const auto hole_clr = gen_crowds::nav::query_clearance(island_mesh, {6.0, 5.0, 0.0}, "plaza_island");
    check(!hole_clr.inside && near(hole_clr.signed_clearance_m, -2.0, 1e-6), "island center clearance is -2.0 m");
    const auto walk_clr = gen_crowds::nav::query_clearance(island_mesh, {2.0, 5.0, 0.0}, "plaza_island");
    check(walk_clr.inside && near(walk_clr.signed_clearance_m, 2.0, 1e-6), "corridor clearance around island is 2.0 m");

    // 4. Two rooms connected by a 1.20 m doorway bottleneck.
    const std::vector<Vec2> two_room = {
        {0.0, 0.0}, {5.0, 0.0}, {5.0, 2.4}, {6.0, 2.4}, {6.0, 0.0}, {11.0, 0.0},
        {11.0, 6.0}, {6.0, 6.0}, {6.0, 3.6}, {5.0, 3.6}, {5.0, 6.0}, {0.0, 6.0},
    };
    const auto door_batch = bake_from_polygons("two_room", two_room, {}, 0.0);
    NavMesh door_mesh;
    door_mesh.add_convex_surface(
        door_batch.surfaces[0].surface_id,
        door_batch.surfaces[0].vertices,
        door_batch.surfaces[0].polygons
    );
    const auto bns = detect_bottlenecks(door_mesh, "two_room", 1.60, 0.35);
    check(bns.size() == 1, "detected exactly 1 doorway bottleneck");
    check(near(bns[0].width_m, 1.20, 1e-4), "doorway width near 1.20 m");
    check(bns[0].lane_capacity == 1, "1.20 m doorway at r=0.35 m has lane_capacity == 1");
    check(bns[0].has_staging_points, "doorway bottleneck provides staging points");
    check(
        gen_crowds::nav::locate_surface(door_mesh, bns[0].staging_points[0], "two_room").on_surface &&
        gen_crowds::nav::locate_surface(door_mesh, bns[0].staging_points[1], "two_room").on_surface,
        "staging points lie on walkable surface"
    );

    // 5. Self-intersecting 2D ring rejected.
    bool threw_bowtie = false;
    try {
        bake_from_polygons("bowtie", {{0, 0}, {4, 4}, {4, 0}, {0, 4}}, {}, 0.0);
    } catch (const std::invalid_argument&) {
        threw_bowtie = true;
    }
    check(threw_bowtie, "self-intersecting ring rejected");

    // 6. Short collinear split edge perturbed by 1e-9 m JSON rounding stays accepted; genuine notch rejected.
    {
        NavMesh rounded_mesh;
        std::vector<Vec3> verts = {
            {0.0, 0.0, 0.0},
            {2.0, 0.0, 0.0},
            {2.001, 1e-9, 0.0},  // 1 mm split edge perturbed inward by 1 nm
            {4.0, 0.0, 0.0},
            {4.0, 3.0, 0.0},
            {0.0, 3.0, 0.0},
        };
        gen_crowds::nav::PolygonInput pin;
        pin.vertex_indices = {0, 1, 2, 3, 4, 5};
        rounded_mesh.add_convex_surface("rounded_collinear", verts, {pin});
        check(rounded_mesh.surface(0).polygons.size() == 1, "sub-micron collinear rounding tolerated");

        NavMesh real_concave;
        verts[2] = {2.001, 1e-3, 0.0};  // 1 mm genuine inward notch
        bool threw_notch = false;
        try {
            real_concave.add_convex_surface("real_notch", verts, {pin});
        } catch (const std::invalid_argument&) {
            threw_notch = true;
        }
        check(threw_notch, "genuine concave notch still rejected");
    }

    // 7. Bottleneck min_width_m filters narrow crevices while keeping valid doorways.
    {
        const auto bns_filtered = detect_bottlenecks(door_mesh, "two_room", 1.60, 0.35, 0.85, "bn", 1.30);
        check(bns_filtered.empty(), "min_width_m=1.30 excludes 1.20 m doorway");
        const auto bns_kept = detect_bottlenecks(door_mesh, "two_room", 1.60, 0.35, 0.85, "bn", 0.50);
        check(bns_kept.size() == 1, "min_width_m=0.50 keeps 1.20 m doorway");
    }
}

void test_clearance_aware_pathfinding_and_funnel() {
    using gen_crowds::math::Vec2;
    using gen_crowds::math::Vec3;
    using gen_crowds::nav::NavMesh;
    using gen_crowds::nav::NavMeshPathfinder;
    using gen_crowds::nav::PortalData;
    using gen_crowds::nav::PortalGeometryMode;
    using gen_crowds::nav::TriangleIndices;
    using gen_crowds::nav::bake_from_polygons;
    using gen_crowds::nav::bake_from_triangles;
    using gen_crowds::nav::detect_bottlenecks;
    using gen_crowds::nav::locate_surface;
    using gen_crowds::nav::segment_clearance;

    const NavMeshPathfinder pf;

    // 1. Rectangular courtyard [0,12]x[0,10] with interior island hole [4,8]x[3,7].
    {
        const std::vector<Vec2> ext = {{0.0, 0.0}, {12.0, 0.0}, {12.0, 10.0}, {0.0, 10.0}};
        const std::vector<std::vector<Vec2>> holes = {{{4.0, 3.0}, {8.0, 3.0}, {8.0, 7.0}, {4.0, 7.0}}};
        const auto batch = bake_from_polygons("courtyard", ext, holes, 0.0);
        NavMesh mesh;
        mesh.add_convex_surface("courtyard", batch.surfaces[0].vertices, batch.surfaces[0].polygons);

        // Straight line from (2, 5) to (10, 5) passes through the island hole; pathfinder must detour around it!
        const double r = 0.35;
        const auto res = pf.find_path(mesh, {2.0, 5.0, 0.0}, "courtyard", {10.0, 5.0, 0.0}, "courtyard", "", r);
        check(res.found, "island detour path found");
        check(res.waypoints.size() >= 3, "island detour has intermediate corner waypoints");
        check(res.total_cost > 8.0, "detour cost exceeds straight-line blocked distance");
        for (std::size_t i = 0; i + 1 < res.waypoints.size(); ++i) {
            const double sclr = segment_clearance(mesh, res.waypoints[i], res.waypoints[i + 1], "courtyard");
            check(sclr >= r - 2e-3, "island detour segment maintains continuous >= 0.35 m clearance");
        }

        // Sharp 90-degree corner bend: (2, 5) -> (6, 1.5) around corner (4, 3).
        const auto bend = pf.find_path(mesh, {2.0, 5.0, 0.0}, "courtyard", {6.0, 1.5, 0.0}, "courtyard", "", r);
        check(bend.found, "90-degree island corner bend found");
        for (std::size_t i = 0; i + 1 < bend.waypoints.size(); ++i) {
            const double sclr = segment_clearance(mesh, bend.waypoints[i], bend.waypoints[i + 1], "courtyard");
            check(sclr >= r - 2e-3, "90-degree corner bend preserves continuous >= 0.35 m clearance");
        }

        // Zero-radius topological query succeeds cleanly too.
        const auto topo = pf.find_path(mesh, {2.0, 5.0, 0.0}, "courtyard", {10.0, 5.0, 0.0}, "courtyard", "", 0.0);
        check(topo.found && topo.waypoints.size() >= 3, "zero-radius topological path succeeds");

        // Negative or NaN planning radius raises invalid_argument.
        bool threw_neg = false;
        try {
            (void)pf.find_path(mesh, {2.0, 5.0, 0.0}, "courtyard", {10.0, 5.0, 0.0}, "courtyard", "", -0.1);
        } catch (const std::invalid_argument&) {
            threw_neg = true;
        }
        check(threw_neg, "negative planning_radius_m rejected");

        // Off-surface goal (inside hole) returns found=false cleanly.
        const auto unreach = pf.find_path(mesh, {2.0, 5.0, 0.0}, "courtyard", {6.0, 5.0, 0.0}, "courtyard", "", r);
        check(!unreach.found && unreach.waypoints.empty(), "off-surface hole goal returns unfound");
    }

    // 2. Two rooms connected by BOTH a 1.20 m doorway (y in [2.2, 3.4]) and a 0.55 m north gap (y in [5.45, 6.00]).
    {
        const std::vector<Vec2> ext = {
            {0.0, 0.0}, {5.0, 0.0}, {5.0, 2.2}, {6.0, 2.2}, {6.0, 0.0}, {11.0, 0.0},
            {11.0, 6.4}, {6.0, 6.4}, {6.0, 6.0}, {5.0, 6.0}, {5.0, 6.4}, {0.0, 6.4},
        };
        const std::vector<std::vector<Vec2>> holes = {{{5.0, 3.4}, {6.0, 3.4}, {6.0, 5.45}, {5.0, 5.45}}};
        const auto batch = bake_from_polygons("two_rooms", ext, holes, 0.0);
        NavMesh mesh;
        mesh.add_convex_surface("two_rooms", batch.surfaces[0].vertices, batch.surfaces[0].polygons);
        const auto bns = detect_bottlenecks(mesh, "two_rooms", 1.60, 0.35);
        for (const auto& bn : bns) {
            mesh.add_bottleneck(bn);
        }

        // Start & goal near the north side (y = 5.7): straight shortcut is the 0.55 m gap!
        // At r = 0.35 m, must reject the 0.55 m gap and detour south through the 1.20 m doorway!
        const auto r35 = pf.find_path(mesh, {2.0, 5.7, 0.0}, "two_rooms", {9.0, 5.7, 0.0}, "two_rooms", "", 0.35);
        check(r35.found, "doorway path found at r=0.35 m");
        bool passed_south_door = false;
        for (const auto& wp : r35.waypoints) {
            if (wp.y < 4.0) {
                passed_south_door = true;
            }
        }
        check(passed_south_door, "r=0.35 m rejects 0.55 m gap and routes through 1.20 m doorway");
        check(!r35.bottleneck_ids.empty(), "traversed bottleneck id recorded");
        for (std::size_t i = 0; i + 1 < r35.waypoints.size(); ++i) {
            const double sclr = segment_clearance(mesh, r35.waypoints[i], r35.waypoints[i + 1], "two_rooms");
            check(sclr >= 0.35 - 2e-3, "doorway route maintains >= 0.35 m clearance");
        }

        // At r = 0.65 m (> 1.20/2), BOTH passages are too narrow -> unfound!
        const auto r65 = pf.find_path(mesh, {2.0, 5.7, 0.0}, "two_rooms", {9.0, 5.7, 0.0}, "two_rooms", "", 0.65);
        check(!r65.found, "r=0.65 m rejects both 0.55 m and 1.20 m doorways");
    }

    // 3. Multi-level portal cost selection, role gating, and sloped ramp 3D elevation grounding.
    {
        NavMesh multi;
        // Ground plaza [0, 12] x [0, 8] at z=0 plus sloped ramp x in [12, 17], y in [2, 6], z: 0 -> 1.5
        std::vector<Vec3> ground_verts = {
            {0, 0, 0}, {12, 0, 0}, {12, 8, 0}, {0, 8, 0},
            {12, 2, 0}, {17, 2, 1.5}, {17, 6, 1.5}, {12, 6, 0},
        };
        std::vector<TriangleIndices> ground_tris = {
            {0, 1, 2}, {0, 2, 3}, {4, 5, 6}, {4, 6, 7},
        };
        const auto gbatch = bake_from_triangles("ground", ground_verts, ground_tris);
        multi.add_convex_surface("ground", gbatch.surfaces[0].vertices, gbatch.surfaces[0].polygons);
        // Upper deck [0, 12] x [0, 8] at z=3.0
        multi.add_surface(
            "upper",
            {{0, 0, 3}, {12, 0, 3}, {12, 8, 3}, {0, 8, 3}},
            {{0, 1, 2}, {0, 2, 3}}
        );

        // Near staff-only portal at x=2, far public portal at x=10.
        PortalData staff_p;
        staff_p.id = "near_staff_lift";
        staff_p.from_surface_id = "ground";
        staff_p.to_surface_id = "upper";
        staff_p.from_point = {2.0, 4.0, 0.0};
        staff_p.to_point = {2.0, 4.0, 3.0};
        staff_p.width_m = 1.2;
        staff_p.allowed_roles = {"staff"};
        multi.add_portal(staff_p);

        PortalData public_p;
        public_p.id = "far_public_stair";
        public_p.from_surface_id = "ground";
        public_p.to_surface_id = "upper";
        public_p.from_point = {10.0, 4.0, 0.0};
        public_p.to_point = {10.0, 4.0, 3.0};
        public_p.width_m = 1.6;
        multi.add_portal(public_p);

        const auto staff_res = pf.find_path(multi, {1.5, 4.0, 0.0}, "ground", {2.5, 4.0, 3.0}, "upper", "staff", 0.35);
        check(staff_res.found && staff_res.portal_ids.size() == 1 && staff_res.portal_ids[0] == "near_staff_lift",
              "staff selects lower-cost near_staff_lift");

        const auto visitor_res = pf.find_path(multi, {1.5, 4.0, 0.0}, "ground", {2.5, 4.0, 3.0}, "upper", "visitor", 0.35);
        check(visitor_res.found && visitor_res.portal_ids.size() == 1 && visitor_res.portal_ids[0] == "far_public_stair",
              "visitor skips restricted lift and routes via far_public_stair");
        check(visitor_res.total_cost > staff_res.total_cost, "detour portal has higher total_cost");

        // Sloped ramp grounding: path from flat ground (6, 4, 0) up ramp to (16, 4, 1.2) inserts slope breakpoint.
        const auto ramp_res = pf.find_path(multi, {6.0, 4.0, 0.0}, "ground", {16.0, 4.0, 1.2}, "ground", "", 0.35);
        check(ramp_res.found && ramp_res.waypoints.size() >= 3, "sloped ramp inserts elevation breakpoint");
        for (const auto& wp : ramp_res.waypoints) {
            const auto loc = locate_surface(multi, wp, "ground");
            check(loc.on_surface && near(wp.z, loc.elevation_z, 1e-3), "ramp waypoint grounded to surface Z");
        }
    }
}

void test_best_effort_local_steering_and_boundary_sliding() {
    using gen_crowds::math::Vec3;
    using gen_crowds::nav::NavMesh;
    using gen_crowds::nav::PortalData;
    using gen_crowds::nav::PortalGeometryMode;
    using gen_crowds::sim::AgentParams;
    using gen_crowds::sim::AgentState;
    using gen_crowds::sim::SteeringCommand;
    using gen_crowds::sim::SteeringKind;
    using gen_crowds::sim::WorldStepper;

    auto arena = std::make_shared<NavMesh>();
    arena->add_surface(
        "floor",
        {{0.0, 0.0, 0.0}, {24.0, 0.0, 0.0}, {24.0, 24.0, 0.0}, {0.0, 24.0, 0.0}},
        {{0, 1, 2}, {0, 2, 3}}
    );
    arena->add_surface(
        "upper",
        {{0.0, 0.0, 3.0}, {24.0, 0.0, 3.0}, {24.0, 24.0, 3.0}, {0.0, 24.0, 3.0}},
        {{0, 1, 2}, {0, 2, 3}}
    );

    const double dt = 1.0 / 30.0;
    const std::array<SteeringKind, 2> kinds = {SteeringKind::PowerLaw, SteeringKind::Orca};

    for (const SteeringKind kind : kinds) {
        // 1. Head-on swap (exact collinear y = 12.0) + determinism check.
        AgentParams pr;
        pr.body_radius_m = 0.28;
        pr.planning_radius_m = 0.35;
        pr.max_speed_mps = 1.5;
        pr.max_accel_mps2 = 1.4;
        pr.max_decel_mps2 = 1.8;
        pr.max_yaw_rate_rad_s = 2.8;

        AgentState s0;
        s0.id = "west";
        s0.position = {4.0, 12.0, 0.0};
        s0.heading_rad = 0.0;
        s0.surface_id = "floor";

        AgentState s1;
        s1.id = "east";
        s1.position = {16.0, 12.0, 0.0};
        s1.heading_rad = 3.14159265358979323846;
        s1.surface_id = "floor";

        WorldStepper step_a(arena, {s0, s1}, {pr, pr}, kind, 1.75);
        WorldStepper step_b(arena, {s0, s1}, {pr, pr}, kind, 1.75);

        SteeringCommand c0;
        c0.active_move = true;
        c0.target_xyz = {16.0, 12.0, 0.0};
        c0.preferred_speed_mps = 1.2;
        c0.target_surface_id = "floor";

        SteeringCommand c1;
        c1.active_move = true;
        c1.target_xyz = {4.0, 12.0, 0.0};
        c1.preferred_speed_mps = 1.2;
        c1.target_surface_id = "floor";

        double min_pair = 1e9;
        for (int t = 0; t < 480; ++t) {
            step_a.step({c0, c1}, dt);
            step_b.step({c0, c1}, dt);
            const auto& st = step_a.states();
            const double d = gen_crowds::math::distance_2d(st[0].position.xy(), st[1].position.xy());
            min_pair = std::min(min_pair, d);
            check(std::isfinite(st[0].position.x) && std::isfinite(st[1].position.x), "finite head-on pos");
            check(st[0].speed_mps <= pr.max_speed_mps + 1e-6, "speed bound respected");
        }
        check(
            gen_crowds::math::distance_2d(step_a.states()[0].position.xy(), {16.0, 12.0}) < 0.35 &&
                gen_crowds::math::distance_2d(step_a.states()[1].position.xy(), {4.0, 12.0}) < 0.35,
            "head-on pair reaches opposite goals"
        );
        check(min_pair >= 2.0 * pr.body_radius_m - 0.02, "head-on pair avoids body penetration");
        check(
            step_a.states()[0].position.x == step_b.states()[0].position.x &&
                step_a.states()[0].position.y == step_b.states()[0].position.y,
            "steering replay is bit-for-bit deterministic"
        );

        // 2. 4-way crossing at (12, 12) + 8-avatar circle swap.
        {
            std::vector<AgentState> circle_states;
            std::vector<AgentParams> circle_params;
            std::vector<SteeringCommand> circle_cmds;
            constexpr int kN = 8;
            constexpr double kRad = 6.5;
            constexpr double kPi = 3.14159265358979323846;
            for (int i = 0; i < kN; ++i) {
                const double ang = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(kN);
                AgentState st;
                st.id = "c" + std::to_string(i);
                st.position = {12.0 + kRad * std::cos(ang), 12.0 + kRad * std::sin(ang), 0.0};
                st.heading_rad = gen_crowds::math::wrap_angle(ang + kPi);
                st.surface_id = "floor";
                circle_states.push_back(st);
                circle_params.push_back(pr);

                SteeringCommand cmd;
                cmd.active_move = true;
                cmd.target_xyz = {12.0 - kRad * std::cos(ang), 12.0 - kRad * std::sin(ang), 0.0};
                cmd.preferred_speed_mps = 1.15;
                cmd.target_surface_id = "floor";
                circle_cmds.push_back(cmd);
            }
            WorldStepper circle_step(arena, circle_states, circle_params, kind, 1.75);
            double circle_min_pair = 1e9;
            for (int t = 0; t < 660; ++t) {
                circle_step.step(circle_cmds, dt);
                const auto& st = circle_step.states();
                for (int i = 0; i < kN; ++i) {
                    check(st[i].wall_clearance_m >= -1e-6, "circle avatar stays on walkable surface");
                    for (int j = i + 1; j < kN; ++j) {
                        circle_min_pair = std::min(
                            circle_min_pair,
                            gen_crowds::math::distance_2d(st[i].position.xy(), st[j].position.xy())
                        );
                    }
                }
            }
            for (int i = 0; i < kN; ++i) {
                const double gdist = gen_crowds::math::distance_2d(
                    circle_step.states()[i].position.xy(), circle_cmds[i].target_xyz.xy()
                );
                check(gdist < 0.50, "circle-swap avatar reaches antipodal goal");
            }
            check(circle_min_pair >= 2.0 * pr.body_radius_m - 0.05, "circle-swap keeps clear body separation");
        }

        // 3. Vertically separated levels do not deflect each other.
        {
            AgentState low = s0;
            low.id = "low";
            AgentState high = s1;
            high.id = "high";
            high.position.z = 3.0;
            high.surface_id = "upper";
            SteeringCommand cl = c0;
            SteeringCommand ch = c1;
            ch.target_xyz.z = 3.0;
            ch.target_surface_id = "upper";
            WorldStepper vert_step(arena, {low, high}, {pr, pr}, kind, 1.75);
            for (int t = 0; t < 240; ++t) {
                vert_step.step({cl, ch}, dt);
                check(std::abs(vert_step.states()[0].position.y - 12.0) < 1e-4, "low agent undeflected by upper");
                check(std::abs(vert_step.states()[1].position.y - 12.0) < 1e-4, "high agent undeflected by lower");
            }
        }

        // 4. Over-constrained cramped hallway & crowded spot: best-effort degrades cleanly with boundary sliding.
        {
            auto tight = std::make_shared<NavMesh>();
            tight->add_surface(
                "hall",
                {{0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {10.0, 0.85, 0.0}, {0.0, 0.85, 0.0}},
                {{0, 1, 2}, {0, 2, 3}}
            );
            AgentState h0;
            h0.id = "h0";
            h0.position = {1.5, 0.425, 0.0};
            h0.heading_rad = 0.0;
            h0.surface_id = "hall";

            AgentState h1;
            h1.id = "h1";
            h1.position = {8.5, 0.425, 0.0};
            h1.heading_rad = 3.14159265358979323846;
            h1.surface_id = "hall";

            // Also test trying to steer directly into the north boundary wall to exercise boundary sliding.
            SteeringCommand hc0;
            hc0.active_move = true;
            hc0.target_xyz = {8.5, 5.0, 0.0};
            hc0.preferred_speed_mps = 1.2;
            hc0.target_surface_id = "hall";

            SteeringCommand hc1;
            hc1.active_move = true;
            hc1.target_xyz = {1.5, 0.425, 0.0};
            hc1.preferred_speed_mps = 1.2;
            hc1.target_surface_id = "hall";

            WorldStepper tight_step(tight, {h0, h1}, {pr, pr}, kind, 1.75);
            for (int t = 0; t < 240; ++t) {
                tight_step.step({hc0, hc1}, dt);
                for (const auto& st : tight_step.states()) {
                    check(
                        std::isfinite(st.position.x) && std::isfinite(st.position.y) &&
                            std::isfinite(st.velocity.x) && std::isfinite(st.velocity.y),
                        "cramped steering stays finite"
                    );
                    check(st.wall_clearance_m >= -1e-4, "boundary sliding keeps cramped avatar on mesh");
                }
            }
        }

        // 5. OffMeshLink and OnMeshSeam portals stay unimpeded by boundary sliding.
        {
            auto bridge_mesh = std::make_shared<NavMesh>();
            bridge_mesh->add_surface(
                "s_a",
                {{0.0, 0.0, 0.0}, {4.0, 0.0, 0.0}, {4.0, 4.0, 0.0}, {0.0, 4.0, 0.0}},
                {{0, 1, 2}, {0, 2, 3}}
            );
            bridge_mesh->add_surface(
                "s_b",
                {{6.0, 0.0, 1.0}, {10.0, 0.0, 1.0}, {10.0, 4.0, 1.0}, {6.0, 4.0, 1.0}},
                {{0, 1, 2}, {0, 2, 3}}
            );
            bridge_mesh->add_surface(
                "s_c",
                {{10.0, 0.0, 1.0}, {14.0, 0.0, 1.0}, {14.0, 4.0, 1.0}, {10.0, 4.0, 1.0}},
                {{0, 1, 2}, {0, 2, 3}}
            );
            PortalData off_p;
            off_p.id = "bridge";
            off_p.geometry_mode = PortalGeometryMode::OffMeshLink;
            off_p.from_surface_id = "s_a";
            off_p.to_surface_id = "s_b";
            off_p.from_point = {4.0, 2.0, 0.0};
            off_p.to_point = {6.0, 2.0, 1.0};
            off_p.width_m = 1.6;
            bridge_mesh->add_portal(off_p);

            PortalData seam_p;
            seam_p.id = "seam";
            seam_p.geometry_mode = PortalGeometryMode::OnMeshSeam;
            seam_p.from_surface_id = "s_b";
            seam_p.to_surface_id = "s_c";
            seam_p.from_point = {10.0, 2.0, 1.0};
            seam_p.to_point = {10.0, 2.0, 1.0};
            seam_p.width_m = 2.0;
            bridge_mesh->add_portal(seam_p);

            AgentState p_agent;
            p_agent.id = "walker";
            p_agent.position = {3.8, 2.0, 0.0};
            p_agent.heading_rad = 0.0;
            p_agent.surface_id = "s_a";

            WorldStepper p_step(bridge_mesh, {p_agent}, {pr}, kind, 1.75);
            SteeringCommand cmd;
            cmd.active_move = true;
            cmd.preferred_speed_mps = 1.2;
            for (int t = 0; t < 300; ++t) {
                const auto& cur = p_step.states()[0];
                if (cur.surface_id == "s_a") {
                    cmd.target_xyz = {6.0, 2.0, 1.0};
                    cmd.target_surface_id = "s_b";
                    cmd.active_portal_id = "bridge";
                } else if (cur.surface_id == "s_b") {
                    cmd.target_xyz = {12.0, 2.0, 1.0};
                    cmd.target_surface_id = "s_c";
                    cmd.active_portal_id = "seam";
                } else {
                    cmd.target_xyz = {12.0, 2.0, 1.0};
                    cmd.target_surface_id = "s_c";
                    cmd.active_portal_id = "";
                }
                p_step.step({cmd}, dt);
            }
            check(p_step.states()[0].surface_id == "s_c", "crossed OffMeshLink and OnMeshSeam cleanly");
            check(near(p_step.states()[0].position.z, 1.0, 1e-3), "portal destination Z grounded");
        }
    }
}

void test_prescribed_actor_states() {
    using namespace gen_crowds::sim;
    auto mesh = std::make_shared<NavMesh>(make_two_level_scene());
    AgentState recorded;
    recorded.id = "recorded";
    recorded.position = {2.0, 2.0, 0.123456789};
    recorded.velocity = {1.234, -0.4, 0.2};
    recorded.heading_rad = -3.123;
    recorded.speed_mps = 1.9;
    recorded.surface_id = "plaza";
    AgentParams profile;
    profile.is_replay = true;
    WorldStepper stepper(mesh, {recorded}, {profile}, SteeringKind::Orca);
    check(stepper.states()[0].position.z == recorded.position.z, "replay initialization preserves elevation");
    SteeringCommand command;
    command.active_move = true;
    command.target_xyz = {11, 9, 0};
    command.preferred_speed_mps = 8;
    AgentState next = recorded;
    next.position = {13.0, 5.0, 0.456789};
    next.velocity = {3.0, 1.0, 2.0};
    next.speed_mps = 3.0;
    next.heading_rad = 3.14;
    next.active_portal_id = "ramp";
    stepper.step({command}, 0.1, {next});
    const auto& result = stepper.states()[0];
    check(result.position.z == next.position.z && result.position.x == next.position.x, "replay bypasses kinematics and projection");
    check(result.velocity.z == next.velocity.z && result.heading_rad == next.heading_rad && result.speed_mps == next.speed_mps, "replay preserves every kinematic channel");
    check(result.active_portal_id == "ramp" && result.surface_id == "plaza", "replay preserves crossing state");
    bool threw = false;
    try { stepper.step({command}, 0.1); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "missing prescribed state rejected");
    next.id = "wrong";
    threw = false;
    try { stepper.step({command}, 0.1, {next}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "wrong prescribed identity rejected");
    check(stepper.states()[0].id == "recorded", "invalid update leaves old state intact");
}

int main() {
    test_prescribed_actor_states();
    test_nav_mesh_and_clearance();
    test_convex_nav_surface_bvh_clearances_and_constraints();
    test_prep_bakers_and_bottlenecks();
    test_clearance_aware_pathfinding_and_funnel();
    test_world_stepper_kinematics_and_vertical_sensing();
    test_best_effort_local_steering_and_boundary_sliding();
    return 0;
}
