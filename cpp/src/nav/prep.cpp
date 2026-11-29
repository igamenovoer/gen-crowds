#include "gen_crowds/nav/prep.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gen_crowds/nav/bvh.hpp"
#include "gen_crowds/nav/clearance.hpp"
#include "mapbox/earcut.hpp"

namespace gen_crowds::nav {
namespace {

struct Cell3D {
    std::int64_t x{0};
    std::int64_t y{0};
    std::int64_t z{0};

    bool operator==(const Cell3D& other) const noexcept = default;
};

struct Cell3DHash {
    std::size_t operator()(const Cell3D& c) const noexcept {
        const std::uint64_t ux = static_cast<std::uint64_t>(c.x);
        const std::uint64_t uy = static_cast<std::uint64_t>(c.y);
        const std::uint64_t uz = static_cast<std::uint64_t>(c.z);
        return static_cast<std::size_t>(
            (ux * 73856093ULL) ^ (uy * 19349663ULL) ^ (uz * 83492791ULL)
        );
    }
};

struct Tri3 {
    std::int32_t i0{0};
    std::int32_t i1{0};
    std::int32_t i2{0};
    math::Vec3 normal{0.0, 0.0, 1.0};
    double area_xy{0.0};
};

void validate_prep_config(const PrepConfig& config) {
    if (!std::isfinite(config.weld_eps_m) || config.weld_eps_m <= 0.0) {
        throw std::invalid_argument("PrepConfig.weld_eps_m must be positive and finite");
    }
    if (!std::isfinite(config.min_triangle_area_m2) || config.min_triangle_area_m2 < 0.0) {
        throw std::invalid_argument("PrepConfig.min_triangle_area_m2 must be >= 0 and finite");
    }
    if (!std::isfinite(config.max_slope_deg) || config.max_slope_deg <= 0.0 ||
        config.max_slope_deg > 90.0) {
        throw std::invalid_argument("PrepConfig.max_slope_deg must be in (0, 90]");
    }
    if (!std::isfinite(config.max_merge_angle_deg) || config.max_merge_angle_deg < 0.0 ||
        config.max_merge_angle_deg > 90.0) {
        throw std::invalid_argument("PrepConfig.max_merge_angle_deg must be in [0, 90]");
    }
    if (config.max_polygon_vertices < 3) {
        throw std::invalid_argument("PrepConfig.max_polygon_vertices must be >= 3");
    }
    if (!std::isfinite(config.t_junction_eps_m) || config.t_junction_eps_m <= 0.0) {
        throw std::invalid_argument("PrepConfig.t_junction_eps_m must be positive and finite");
    }
    if (!std::isfinite(config.ring_simplify_eps_m) || config.ring_simplify_eps_m < 0.0) {
        throw std::invalid_argument("PrepConfig.ring_simplify_eps_m must be >= 0 and finite");
    }
    if (!std::isfinite(config.default_traversal_cost) || config.default_traversal_cost <= 0.0) {
        throw std::invalid_argument("PrepConfig.default_traversal_cost must be positive");
    }
}

std::array<std::int32_t, 3> sorted_tri_key(std::int32_t a, std::int32_t b, std::int32_t c) noexcept {
    std::array<std::int32_t, 3> k{a, b, c};
    std::sort(k.begin(), k.end());
    return k;
}

math::Vec3 compute_triangle_normal_up(
    const math::Vec3& v0, const math::Vec3& v1, const math::Vec3& v2
) noexcept {
    math::Vec3 n = math::normalized_or_up(math::cross(v1 - v0, v2 - v0));
    if (n.z < 0.0) {
        n = n * -1.0;
    }
    return n;
}

bool triangles_overlap_2d_strict(
    const std::vector<math::Vec3>& vertices,
    const Tri3& a,
    const Tri3& b,
    double sep_eps = 1e-7
) noexcept {
    const std::array<math::Vec2, 3> pa = {
        vertices[static_cast<std::size_t>(a.i0)].xy(),
        vertices[static_cast<std::size_t>(a.i1)].xy(),
        vertices[static_cast<std::size_t>(a.i2)].xy(),
    };
    const std::array<math::Vec2, 3> pb = {
        vertices[static_cast<std::size_t>(b.i0)].xy(),
        vertices[static_cast<std::size_t>(b.i1)].xy(),
        vertices[static_cast<std::size_t>(b.i2)].xy(),
    };
    const auto sep = [&](const std::array<math::Vec2, 3>& p_edges,
                         const std::array<math::Vec2, 3>& p_other) noexcept {
        for (std::size_t i = 0; i < 3; ++i) {
            const math::Vec2 edge = p_edges[(i + 1) % 3] - p_edges[i];
            const math::Vec2 axis = math::normalized_or_zero({edge.y, -edge.x});
            if (math::norm_sq(axis) <= 1e-24) {
                continue;
            }
            double min_a = math::dot(p_edges[0], axis);
            double max_a = min_a;
            for (std::size_t k = 1; k < 3; ++k) {
                const double pr = math::dot(p_edges[k], axis);
                min_a = std::min(min_a, pr);
                max_a = std::max(max_a, pr);
            }
            double min_b = math::dot(p_other[0], axis);
            double max_b = min_b;
            for (std::size_t k = 1; k < 3; ++k) {
                const double pr = math::dot(p_other[k], axis);
                min_b = std::min(min_b, pr);
                max_b = std::max(max_b, pr);
            }
            if (max_a <= min_b + sep_eps || max_b <= min_a + sep_eps) {
                return true;
            }
        }
        return false;
    };
    return !sep(pa, pb) && !sep(pb, pa);
}

Aabb2D tri_aabb_2d(const std::vector<math::Vec3>& vertices, const Tri3& t) noexcept {
    Aabb2D box;
    box.expand(vertices[static_cast<std::size_t>(t.i0)].xy());
    box.expand(vertices[static_cast<std::size_t>(t.i1)].xy());
    box.expand(vertices[static_cast<std::size_t>(t.i2)].xy());
    return box;
}

std::vector<Tri3> split_t_junctions(
    const std::vector<math::Vec3>& vertices,
    const std::vector<Tri3>& input_tris,
    double eps_m,
    double min_area_m2,
    std::size_t& out_splits
) {
    if (input_tris.empty() || vertices.empty()) {
        return input_tris;
    }

    std::vector<Aabb2D> vert_bounds;
    vert_bounds.reserve(vertices.size());
    for (const auto& v : vertices) {
        Aabb2D b;
        b.expand(v.xy());
        vert_bounds.push_back(b);
    }
    Bvh2D vert_bvh;
    vert_bvh.build(vert_bounds, 8);

    std::vector<Tri3> result;
    result.reserve(input_tris.size());

    struct PendingTri {
        Tri3 tri;
        int depth{0};
    };
    std::queue<PendingTri> queue;
    for (const auto& t : input_tris) {
        queue.push({t, 0});
    }

    constexpr int kMaxSplitDepth = 64;
    while (!queue.empty()) {
        const PendingTri item = queue.front();
        queue.pop();
        const Tri3& t = item.tri;
        if (item.depth >= kMaxSplitDepth) {
            result.push_back(t);
            continue;
        }

        const std::array<std::int32_t, 3> idx = {t.i0, t.i1, t.i2};
        bool did_split = false;

        for (std::size_t e = 0; e < 3 && !did_split; ++e) {
            const std::int32_t u = idx[e];
            const std::int32_t v = idx[(e + 1) % 3];
            const std::int32_t opp = idx[(e + 2) % 3];
            const math::Vec3& vu = vertices[static_cast<std::size_t>(u)];
            const math::Vec3& vv = vertices[static_cast<std::size_t>(v)];
            const math::Vec3 ab = vv - vu;
            const double ab_sq = math::norm_sq(ab);
            if (ab_sq <= 1e-18) {
                continue;
            }
            Aabb2D edge_box;
            edge_box.expand(vu.xy());
            edge_box.expand(vv.xy());

            std::int32_t best_split_v = -1;
            double best_param_dist_to_mid = std::numeric_limits<double>::infinity();

            vert_bvh.query_aabb(
                edge_box,
                eps_m,
                [&](std::uint32_t cand_u32) {
                    const auto cand = static_cast<std::int32_t>(cand_u32);
                    if (cand == u || cand == v || cand == opp) {
                        return;
                    }
                    const math::Vec3& vp = vertices[cand_u32];
                    const double param = math::dot(vp - vu, ab) / ab_sq;
                    if (param <= 1e-5 || param >= 1.0 - 1e-5) {
                        return;
                    }
                    const math::Vec3 proj = vu + ab * param;
                    if (math::distance_3d(vp, proj) <= eps_m) {
                        const double mid_dist = std::abs(param - 0.5);
                        if (mid_dist < best_param_dist_to_mid) {
                            best_param_dist_to_mid = mid_dist;
                            best_split_v = cand;
                        }
                    }
                }
            );

            if (best_split_v >= 0) {
                const auto make_sub = [&](std::int32_t a, std::int32_t b, std::int32_t c) {
                    const auto& va = vertices[static_cast<std::size_t>(a)];
                    const auto& vb = vertices[static_cast<std::size_t>(b)];
                    const auto& vc = vertices[static_cast<std::size_t>(c)];
                    const double area2 = math::cross_z(vb.xy() - va.xy(), vc.xy() - va.xy());
                    if (std::abs(area2) * 0.5 <= min_area_m2) {
                        return;
                    }
                    Tri3 sub{a, b, c, t.normal, std::abs(area2) * 0.5};
                    if (area2 < 0.0) {
                        std::swap(sub.i1, sub.i2);
                    }
                    sub.normal = compute_triangle_normal_up(
                        vertices[static_cast<std::size_t>(sub.i0)],
                        vertices[static_cast<std::size_t>(sub.i1)],
                        vertices[static_cast<std::size_t>(sub.i2)]
                    );
                    queue.push({sub, item.depth + 1});
                };
                make_sub(u, best_split_v, opp);
                make_sub(best_split_v, v, opp);
                out_splits += 1;
                did_split = true;
            }
        }

        if (!did_split) {
            result.push_back(t);
        }
    }

    // Deduplicate after splitting in case identical sub-triangles arose.
    std::set<std::array<std::int32_t, 3>> seen;
    std::vector<Tri3> deduped;
    deduped.reserve(result.size());
    for (const auto& t : result) {
        if (seen.insert(sorted_tri_key(t.i0, t.i1, t.i2)).second) {
            deduped.push_back(t);
        }
    }
    return deduped;
}

bool is_valid_convex_ring(
    const std::vector<math::Vec3>& vertices,
    const std::vector<std::int32_t>& ring
) noexcept {
    const std::size_t n = ring.size();
    if (n < 3) {
        return false;
    }
    std::unordered_set<std::int32_t> unique_v;
    unique_v.reserve(n);
    double area2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!unique_v.insert(ring[i]).second) {
            return false;
        }
        const auto& va = vertices[static_cast<std::size_t>(ring[i])];
        const auto& vb = vertices[static_cast<std::size_t>(ring[(i + 1) % n])];
        area2 += va.x * vb.y - vb.x * va.y;
    }
    if (area2 <= 1e-12) {
        return false;
    }
    double total_turn = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const math::Vec2 vp = vertices[static_cast<std::size_t>(ring[(i + n - 1) % n])].xy();
        const math::Vec2 vc = vertices[static_cast<std::size_t>(ring[i])].xy();
        const math::Vec2 vn = vertices[static_cast<std::size_t>(ring[(i + 1) % n])].xy();
        const math::Vec2 e1 = vc - vp;
        const math::Vec2 e2 = vn - vc;
        const double l1 = math::norm(e1);
        const double l2 = math::norm(e2);
        if (l1 <= 1e-9 || l2 <= 1e-9) {
            return false;
        }
        const double cz = math::cross_z(e1, e2);
        const double dt = math::dot(e1, e2);
        if (cz < -1e-8 * l1 * l2) {
            return false;
        }
        if (std::abs(cz) <= 1e-8 * l1 * l2 && dt < 0.0) {
            return false;
        }
        total_turn += std::atan2(std::max(0.0, cz), dt);
    }
    return std::abs(total_turn - 2.0 * std::numbers::pi) <= 1e-2;
}

math::Vec3 compute_ring_normal_up(
    const std::vector<math::Vec3>& vertices,
    const std::vector<std::int32_t>& ring
) noexcept {
    math::Vec3 accum{0.0, 0.0, 0.0};
    const std::size_t n = ring.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& va = vertices[static_cast<std::size_t>(ring[i])];
        const auto& vb = vertices[static_cast<std::size_t>(ring[(i + 1) % n])];
        accum.x += (va.y - vb.y) * (va.z + vb.z);
        accum.y += (va.z - vb.z) * (va.x + vb.x);
        accum.z += (va.x - vb.x) * (va.y + vb.y);
    }
    math::Vec3 nrm = math::normalized_or_up(accum);
    if (nrm.z < 0.0) {
        nrm = nrm * -1.0;
    }
    return nrm;
}

// Merge two CCW convex rings sharing a maximal contiguous directed chain (in reverse order between A and B).
std::optional<std::vector<std::int32_t>> try_merge_rings(
    const std::vector<math::Vec3>& vertices,
    const std::vector<std::int32_t>& ring_a,
    const std::vector<std::int32_t>& ring_b,
    const std::vector<int>& vertex_use_count,
    double weld_eps_m,
    std::size_t max_vertices
) {
    const std::size_t na = ring_a.size();
    const std::size_t nb = ring_b.size();

    // Mark directed edges of ring_a that appear reversed in ring_b.
    std::vector<bool> shared_a(na, false);
    std::vector<std::size_t> match_b(na, nb);
    std::size_t shared_count = 0;
    for (std::size_t i = 0; i < na; ++i) {
        const std::int32_t u = ring_a[i];
        const std::int32_t v = ring_a[(i + 1) % na];
        for (std::size_t j = 0; j < nb; ++j) {
            if (ring_b[j] == v && ring_b[(j + 1) % nb] == u) {
                shared_a[i] = true;
                match_b[i] = j;
                shared_count += 1;
                break;
            }
        }
    }
    if (shared_count == 0 || shared_count >= na || shared_count >= nb) {
        return std::nullopt;
    }

    // Verify shared edges form ONE contiguous chain on ring_a (otherwise merging creates a hole!).
    std::size_t chain_start_a = na;
    for (std::size_t i = 0; i < na; ++i) {
        if (shared_a[i] && !shared_a[(i + na - 1) % na]) {
            if (chain_start_a != na) {
                return std::nullopt;  // Disjoint shared edge runs -> would create a hole.
            }
            chain_start_a = i;
        }
    }
    if (chain_start_a == na) {
        return std::nullopt;
    }

    // Walk along ring_a starting at chain_start_a for shared_count edges;
    // on ring_b those edges must appear contiguously in reverse order.
    const std::size_t chain_end_a = (chain_start_a + shared_count) % na;
    const std::size_t b_at_end_a = match_b[(chain_start_a + shared_count - 1) % na];
    const std::size_t b_after_chain = (match_b[chain_start_a] + 1) % nb;

    // Verify contiguity on ring_b.
    for (std::size_t k = 0; k + 1 < shared_count; ++k) {
        const std::size_t idx_a = (chain_start_a + k) % na;
        const std::size_t next_a = (chain_start_a + k + 1) % na;
        const std::size_t expected_b = (match_b[idx_a] + nb - 1) % nb;
        if (match_b[next_a] != expected_b) {
            return std::nullopt;
        }
    }

    // Construct spliced ring:
    // Start at ring_a[chain_end_a] == ring_b[b_at_end_a], follow ring_a's non-shared edges
    // around to ring_a[chain_start_a] == ring_b[b_after_chain], then follow ring_b's non-shared edges
    // back to ring_b[b_at_end_a].
    std::vector<std::int32_t> merged;
    merged.reserve(na + nb - 2 * shared_count);
    for (std::size_t k = 0; k < na - shared_count; ++k) {
        merged.push_back(ring_a[(chain_end_a + k) % na]);
    }
    for (std::size_t k = 0; k < nb - shared_count; ++k) {
        merged.push_back(ring_b[(b_after_chain + k) % nb]);
    }

    // Simplify collinear boundary-only splice vertices used by NO third active polygon
    // (other_uses == vertex_use_count[vi] - in_a - in_b == 0), so no neighbor can ever suffer a T-junction.
    std::unordered_set<std::int32_t> set_a(ring_a.begin(), ring_a.end());
    std::unordered_set<std::int32_t> set_b(ring_b.begin(), ring_b.end());
    bool removed_any = true;
    while (removed_any && merged.size() > 3) {
        removed_any = false;
        const std::size_t m = merged.size();
        for (std::size_t i = 0; i < m; ++i) {
            const std::int32_t vi = merged[i];
            const int own_uses = (set_a.contains(vi) ? 1 : 0) + (set_b.contains(vi) ? 1 : 0);
            if (vertex_use_count[static_cast<std::size_t>(vi)] > own_uses) {
                continue;
            }
            const auto& vp = vertices[static_cast<std::size_t>(merged[(i + m - 1) % m])];
            const auto& vc = vertices[static_cast<std::size_t>(vi)];
            const auto& vn = vertices[static_cast<std::size_t>(merged[(i + 1) % m])];
            const math::Vec2 e1 = vc.xy() - vp.xy();
            const math::Vec2 e2 = vn.xy() - vc.xy();
            const double l1 = math::norm(e1);
            const double l2 = math::norm(e2);
            if (l1 <= 1e-12 || l2 <= 1e-12) {
                continue;
            }
            const double cz = math::cross_z(e1, e2);
            const double dt = math::dot(e1, e2);
            if (std::abs(cz) <= 1e-7 * l1 * l2 && dt > 0.0) {
                const math::Vec3 seg = vn - vp;
                const double seg_sq = math::norm_sq(seg);
                const double t = seg_sq > 1e-18 ? std::clamp(math::dot(vc - vp, seg) / seg_sq, 0.0, 1.0) : 0.0;
                if (math::distance_3d(vc, vp + seg * t) <= weld_eps_m) {
                    merged.erase(merged.begin() + static_cast<std::ptrdiff_t>(i));
                    removed_any = true;
                    break;
                }
            }
        }
    }

    if (merged.size() < 3 || merged.size() > max_vertices) {
        return std::nullopt;
    }
    if (!is_valid_convex_ring(vertices, merged)) {
        return std::nullopt;
    }
    return merged;
}

PreparedNavSurfaceData merge_layer_and_compact(
    std::string surface_id,
    const std::vector<math::Vec3>& all_vertices,
    const std::vector<Tri3>& layer_tris,
    const PrepConfig& config
) {
    struct ActivePoly {
        std::vector<std::int32_t> ring;
        math::Vec3 normal{0.0, 0.0, 1.0};
        bool alive{true};
    };

    std::vector<ActivePoly> polys;
    polys.reserve(layer_tris.size());
    std::vector<int> vertex_use_count(all_vertices.size(), 0);
    for (const auto& t : layer_tris) {
        ActivePoly p;
        p.ring = {t.i0, t.i1, t.i2};
        p.normal = t.normal;
        polys.push_back(std::move(p));
        vertex_use_count[static_cast<std::size_t>(t.i0)] += 1;
        vertex_use_count[static_cast<std::size_t>(t.i1)] += 1;
        vertex_use_count[static_cast<std::size_t>(t.i2)] += 1;
    }

    const double cos_max_angle = std::cos(config.max_merge_angle_deg * (std::numbers::pi / 180.0));

    // Hertel-Mehlhorn greedy passes prioritizing longest shared edges first.
    bool merged_in_pass = true;
    while (merged_in_pass) {
        merged_in_pass = false;
        std::map<std::pair<std::int32_t, std::int32_t>, std::vector<std::size_t>> edge_owners;
        for (std::size_t pi = 0; pi < polys.size(); ++pi) {
            if (!polys[pi].alive) {
                continue;
            }
            const auto& ring = polys[pi].ring;
            const std::size_t n = ring.size();
            for (std::size_t e = 0; e < n; ++e) {
                const std::int32_t u = ring[e];
                const std::int32_t v = ring[(e + 1) % n];
                edge_owners[{std::min(u, v), std::max(u, v)}].push_back(pi);
            }
        }

        struct MergeCandidate {
            double edge_len_sq{0.0};
            std::size_t a{0};
            std::size_t b{0};
        };
        std::vector<MergeCandidate> candidates;
        std::set<std::pair<std::size_t, std::size_t>> seen_pairs;
        for (const auto& [ekey, owners] : edge_owners) {
            if (owners.size() != 2 || owners[0] == owners[1]) {
                continue;
            }
            const std::size_t pa = std::min(owners[0], owners[1]);
            const std::size_t pb = std::max(owners[0], owners[1]);
            if (!seen_pairs.insert({pa, pb}).second) {
                continue;
            }
            const auto& vu = all_vertices[static_cast<std::size_t>(ekey.first)];
            const auto& vv = all_vertices[static_cast<std::size_t>(ekey.second)];
            candidates.push_back({math::norm_sq(vv.xy() - vu.xy()), pa, pb});
        }
        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const MergeCandidate& lhs, const MergeCandidate& rhs) {
                if (lhs.edge_len_sq != rhs.edge_len_sq) {
                    return lhs.edge_len_sq > rhs.edge_len_sq;
                }
                if (lhs.a != rhs.a) {
                    return lhs.a < rhs.a;
                }
                return lhs.b < rhs.b;
            }
        );

        for (const auto& cand : candidates) {
            if (!polys[cand.a].alive || !polys[cand.b].alive) {
                continue;
            }
            if (math::dot(polys[cand.a].normal, polys[cand.b].normal) < cos_max_angle) {
                continue;
            }
            auto merged = try_merge_rings(
                all_vertices,
                polys[cand.a].ring,
                polys[cand.b].ring,
                vertex_use_count,
                config.weld_eps_m,
                config.max_polygon_vertices
            );
            if (!merged.has_value()) {
                continue;
            }

            // Update vertex use counts cleanly: remove A and B, add merged.
            for (const std::int32_t vi : polys[cand.a].ring) {
                vertex_use_count[static_cast<std::size_t>(vi)] -= 1;
            }
            for (const std::int32_t vi : polys[cand.b].ring) {
                vertex_use_count[static_cast<std::size_t>(vi)] -= 1;
            }
            for (const std::int32_t vi : *merged) {
                vertex_use_count[static_cast<std::size_t>(vi)] += 1;
            }
            polys[cand.a].ring = std::move(*merged);
            polys[cand.a].normal = compute_ring_normal_up(all_vertices, polys[cand.a].ring);
            polys[cand.b].alive = false;
            merged_in_pass = true;
        }
    }

    // Compact used vertices into the output PreparedNavSurfaceData.
    PreparedNavSurfaceData out;
    out.surface_id = std::move(surface_id);
    std::unordered_map<std::int32_t, std::int32_t> remap;
    std::map<std::pair<std::int32_t, std::int32_t>, int> edge_counts;

    for (const auto& p : polys) {
        if (!p.alive) {
            continue;
        }
        PolygonInput pin;
        pin.area_tag = config.default_area_tag;
        pin.traversal_cost = config.default_traversal_cost;
        pin.vertex_indices.reserve(p.ring.size());
        for (const std::int32_t old_vi : p.ring) {
            auto it = remap.find(old_vi);
            if (it == remap.end()) {
                const auto new_vi = static_cast<std::int32_t>(out.vertices.size());
                out.vertices.push_back(all_vertices[static_cast<std::size_t>(old_vi)]);
                it = remap.emplace(old_vi, new_vi).first;
            }
            pin.vertex_indices.push_back(it->second);
        }
        const std::size_t n = pin.vertex_indices.size();
        for (std::size_t e = 0; e < n; ++e) {
            const std::int32_t u = pin.vertex_indices[e];
            const std::int32_t v = pin.vertex_indices[(e + 1) % n];
            edge_counts[{std::min(u, v), std::max(u, v)}] += 1;
        }
        out.polygons.push_back(std::move(pin));
    }

    for (const auto& [k, cnt] : edge_counts) {
        (void)k;
        if (cnt == 1) {
            out.boundary_edge_count += 1;
        }
    }
    return out;
}

double ring_signed_area_2d(const std::vector<math::Vec2>& ring) noexcept {
    double a2 = 0.0;
    const std::size_t n = ring.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& va = ring[i];
        const auto& vb = ring[(i + 1) % n];
        a2 += va.x * vb.y - vb.x * va.y;
    }
    return 0.5 * a2;
}

std::vector<math::Vec2> simplify_ring_2d(
    const std::vector<math::Vec2>& raw, double eps_m, const std::string& label
) {
    if (raw.size() < 3) {
        throw std::invalid_argument(label + " must contain at least 3 vertices");
    }
    std::vector<math::Vec2> cleaned;
    cleaned.reserve(raw.size());
    for (const auto& p : raw) {
        if (!math::is_finite(p)) {
            throw std::invalid_argument(label + " contains non-finite coordinates");
        }
        if (cleaned.empty() || math::distance_2d(cleaned.back(), p) > eps_m) {
            cleaned.push_back(p);
        }
    }
    while (cleaned.size() >= 2 && math::distance_2d(cleaned.front(), cleaned.back()) <= eps_m) {
        cleaned.pop_back();
    }

    // Remove nearly collinear consecutive vertices along straight segments.
    bool removed = true;
    while (removed && cleaned.size() >= 3) {
        removed = false;
        const std::size_t n = cleaned.size();
        for (std::size_t i = 0; i < n; ++i) {
            const math::Vec2& prev = cleaned[(i + n - 1) % n];
            const math::Vec2& curr = cleaned[i];
            const math::Vec2& next = cleaned[(i + 1) % n];
            const math::Vec2 e1 = curr - prev;
            const math::Vec2 e2 = next - curr;
            const double l1 = math::norm(e1);
            const double l2 = math::norm(e2);
            if (l1 <= eps_m || l2 <= eps_m) {
                cleaned.erase(cleaned.begin() + static_cast<std::ptrdiff_t>(i));
                removed = true;
                break;
            }
            const double cross_mag = std::abs(math::cross_z(e1, e2));
            const double dot_val = math::dot(e1, e2);
            if (dot_val > 0.0 && cross_mag <= eps_m * std::max(l1, l2)) {
                cleaned.erase(cleaned.begin() + static_cast<std::ptrdiff_t>(i));
                removed = true;
                break;
            }
        }
    }
    if (cleaned.size() < 3) {
        throw std::invalid_argument(label + " collapsed to fewer than 3 vertices after simplification");
    }
    return cleaned;
}

bool ring_self_intersects_2d(const std::vector<math::Vec2>& ring) noexcept {
    const std::size_t n = ring.size();
    for (std::size_t i = 0; i < n; ++i) {
        const math::Vec2& a = ring[i];
        const math::Vec2& b = ring[(i + 1) % n];
        for (std::size_t j = i + 2; j < n; ++j) {
            if (i == 0 && j + 1 == n) {
                continue;  // Adjacent wrap-around edges share vertex 0.
            }
            const math::Vec2& c = ring[j];
            const math::Vec2& d = ring[(j + 1) % n];
            if (math::segments_intersect_2d(a, b, c, d, 1e-10)) {
                return true;
            }
        }
    }
    return false;
}

bool rings_intersect_2d(
    const std::vector<math::Vec2>& r1, const std::vector<math::Vec2>& r2
) noexcept {
    const std::size_t n1 = r1.size();
    const std::size_t n2 = r2.size();
    for (std::size_t i = 0; i < n1; ++i) {
        const math::Vec2& a = r1[i];
        const math::Vec2& b = r1[(i + 1) % n1];
        for (std::size_t j = 0; j < n2; ++j) {
            const math::Vec2& c = r2[j];
            const math::Vec2& d = r2[(j + 1) % n2];
            if (math::segments_intersect_2d(a, b, c, d, 1e-10)) {
                return true;
            }
        }
    }
    return false;
}

bool point_strictly_inside_ring_2d(
    const math::Vec2& p, const std::vector<math::Vec2>& ring
) noexcept {
    bool inside = false;
    const std::size_t n = ring.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const auto& pi = ring[i];
        const auto& pj = ring[j];
        if (math::point_segment_distance_2d(p, pj, pi) <= 1e-9) {
            return false;
        }
        const bool cond = (pi.y > p.y) != (pj.y > p.y);
        if (cond) {
            const double x_int = pj.x + (p.y - pj.y) * (pi.x - pj.x) / (pi.y - pj.y);
            if (p.x < x_int) {
                inside = !inside;
            }
        }
    }
    return inside;
}

}  // namespace

PreparedSurfaceBatchData bake_from_triangles(
    std::string_view base_surface_id,
    const std::vector<math::Vec3>& vertices,
    const std::vector<TriangleIndices>& triangles,
    const PrepConfig& config
) {
    if (base_surface_id.empty()) {
        throw std::invalid_argument("base_surface_id must be non-empty");
    }
    validate_prep_config(config);
    if (vertices.size() < 3) {
        throw std::invalid_argument("bake_from_triangles requires at least 3 vertices");
    }
    if (triangles.empty()) {
        throw std::invalid_argument("bake_from_triangles requires at least 1 triangle");
    }
    for (const auto& v : vertices) {
        if (!math::is_finite(v)) {
            throw std::invalid_argument("bake_from_triangles received non-finite vertex coordinates");
        }
    }
    const auto nv_i64 = static_cast<std::int64_t>(vertices.size());
    for (const auto& t : triangles) {
        if (t.i0 < 0 || t.i0 >= nv_i64 || t.i1 < 0 || t.i1 >= nv_i64 || t.i2 < 0 ||
            t.i2 >= nv_i64) {
            throw std::invalid_argument("bake_from_triangles received out-of-range triangle index");
        }
    }

    PrepReport report;
    report.input_triangles = triangles.size();

    // 1. 3D spatial vertex welding.
    const double cell_size = std::max(config.weld_eps_m, 1e-9);
    const double inv_cell = 1.0 / cell_size;
    std::unordered_map<Cell3D, std::vector<std::int32_t>, Cell3DHash> grid;
    grid.reserve(vertices.size());
    std::vector<math::Vec3> welded;
    welded.reserve(vertices.size());
    std::vector<std::int32_t> remap(vertices.size(), -1);

    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto& v = vertices[i];
        const Cell3D base{
            static_cast<std::int64_t>(std::floor(v.x * inv_cell)),
            static_cast<std::int64_t>(std::floor(v.y * inv_cell)),
            static_cast<std::int64_t>(std::floor(v.z * inv_cell)),
        };
        std::int32_t matched = -1;
        for (std::int64_t dx = -1; dx <= 1 && matched < 0; ++dx) {
            for (std::int64_t dy = -1; dy <= 1 && matched < 0; ++dy) {
                for (std::int64_t dz = -1; dz <= 1 && matched < 0; ++dz) {
                    const auto it = grid.find({base.x + dx, base.y + dy, base.z + dz});
                    if (it == grid.end()) {
                        continue;
                    }
                    for (const std::int32_t cand : it->second) {
                        if (math::distance_3d(v, welded[static_cast<std::size_t>(cand)]) <=
                            config.weld_eps_m) {
                            matched = cand;
                            break;
                        }
                    }
                }
            }
        }
        if (matched < 0) {
            matched = static_cast<std::int32_t>(welded.size());
            welded.push_back(v);
            grid[base].push_back(matched);
        }
        remap[i] = matched;
    }
    report.welded_vertices = welded.size();

    // 2. Degenerate, slope, and duplicate filtering.
    std::vector<Tri3> surviving;
    surviving.reserve(triangles.size());
    std::set<std::array<std::int32_t, 3>> seen_tris;
    for (const auto& t : triangles) {
        std::int32_t a = remap[static_cast<std::size_t>(t.i0)];
        std::int32_t b = remap[static_cast<std::size_t>(t.i1)];
        std::int32_t c = remap[static_cast<std::size_t>(t.i2)];
        if (a == b || b == c || c == a) {
            report.dropped_degenerate_triangles += 1;
            continue;
        }
        const auto& va = welded[static_cast<std::size_t>(a)];
        const auto& vb = welded[static_cast<std::size_t>(b)];
        const auto& vc = welded[static_cast<std::size_t>(c)];
        const double area2 = math::cross_z(vb.xy() - va.xy(), vc.xy() - va.xy());
        const double area_xy = 0.5 * std::abs(area2);
        const double max_edge = std::max({
            math::distance_2d(va.xy(), vb.xy()),
            math::distance_2d(vb.xy(), vc.xy()),
            math::distance_2d(vc.xy(), va.xy()),
        });
        const double min_altitude = max_edge > 1e-12 ? (2.0 * area_xy / max_edge) : 0.0;
        if (area_xy <= config.min_triangle_area_m2 || min_altitude <= 1e-6) {
            report.dropped_degenerate_triangles += 1;
            continue;
        }
        if (area2 < 0.0) {
            std::swap(b, c);
        }
        const math::Vec3 nrm = compute_triangle_normal_up(
            welded[static_cast<std::size_t>(a)],
            welded[static_cast<std::size_t>(b)],
            welded[static_cast<std::size_t>(c)]
        );
        const double slope_deg =
            std::acos(std::clamp(nrm.z, -1.0, 1.0)) * (180.0 / std::numbers::pi);
        if (slope_deg > config.max_slope_deg) {
            report.dropped_slope_triangles += 1;
            continue;
        }
        if (!seen_tris.insert(sorted_tri_key(a, b, c)).second) {
            report.duplicate_triangles_dropped += 1;
            continue;
        }
        surviving.push_back({a, b, c, nrm, area_xy});
    }

    if (surviving.empty()) {
        throw std::invalid_argument(
            "bake_from_triangles yielded no valid walkable triangles after filtering"
        );
    }

    // 3. Deterministic T-junction edge splitting.
    if (config.fix_t_junctions) {
        surviving = split_t_junctions(
            welded, surviving, config.t_junction_eps_m, config.min_triangle_area_m2,
            report.t_junction_splits
        );
    }

    // 4. Non-manifold cleanup: keep the best-aligned opposite-winding pair on any edge with >2 faces.
    std::vector<bool> tri_alive(surviving.size(), true);
    {
        struct EdgeFace {
            std::size_t tri_idx;
            std::int32_t dir_a;
            std::int32_t dir_b;
        };
        std::map<std::pair<std::int32_t, std::int32_t>, std::vector<EdgeFace>> edge_faces;
        for (std::size_t ti = 0; ti < surviving.size(); ++ti) {
            const auto& t = surviving[ti];
            const std::array<std::pair<std::int32_t, std::int32_t>, 3> es = {{
                {t.i0, t.i1},
                {t.i1, t.i2},
                {t.i2, t.i0},
            }};
            for (const auto& [ea, eb] : es) {
                edge_faces[{std::min(ea, eb), std::max(ea, eb)}].push_back({ti, ea, eb});
            }
        }
        for (const auto& [key, faces] : edge_faces) {
            (void)key;
            std::vector<EdgeFace> active;
            for (const auto& f : faces) {
                if (tri_alive[f.tri_idx]) {
                    active.push_back(f);
                }
            }
            if (active.size() <= 2) {
                continue;
            }
            // Pick best opposite-winding pair (highest normal alignment + largest combined area).
            std::size_t keep_a = active[0].tri_idx;
            std::size_t keep_b = active[1].tri_idx;
            double best_score = -std::numeric_limits<double>::infinity();
            bool found_opposite = false;
            for (std::size_t i = 0; i < active.size(); ++i) {
                for (std::size_t j = i + 1; j < active.size(); ++j) {
                    const bool opposite =
                        (active[i].dir_a == active[j].dir_b && active[i].dir_b == active[j].dir_a);
                    const double score =
                        (opposite ? 10.0 : 0.0) +
                        math::dot(
                            surviving[active[i].tri_idx].normal,
                            surviving[active[j].tri_idx].normal
                        ) +
                        1e-3 * (surviving[active[i].tri_idx].area_xy +
                                surviving[active[j].tri_idx].area_xy);
                    if (score > best_score) {
                        best_score = score;
                        keep_a = active[i].tri_idx;
                        keep_b = active[j].tri_idx;
                        found_opposite = opposite;
                    }
                }
            }
            (void)found_opposite;
            for (const auto& f : active) {
                if (f.tri_idx != keep_a && f.tri_idx != keep_b) {
                    tri_alive[f.tri_idx] = false;
                    report.non_manifold_faces_dropped += 1;
                }
            }
        }
        if (report.non_manifold_faces_dropped > 0) {
            report.warnings.push_back(
                "Dropped " + std::to_string(report.non_manifold_faces_dropped) +
                " non-manifold fin triangle(s) to enforce manifold surface topology"
            );
        }
    }

    std::vector<Tri3> manifold_tris;
    manifold_tris.reserve(surviving.size());
    for (std::size_t ti = 0; ti < surviving.size(); ++ti) {
        if (tri_alive[ti]) {
            manifold_tris.push_back(surviving[ti]);
        }
    }
    if (manifold_tris.empty()) {
        throw std::invalid_argument("No valid manifold triangles remained after cleanup");
    }

    // 5. Partition into strictly 2.5D non-overlapping elevation layers (ADR-0001).
    // First extract edge-connected components across opposite-winding shared edges.
    std::vector<std::vector<std::size_t>> adj(manifold_tris.size());
    {
        struct EF {
            std::size_t ti;
            std::int32_t a;
            std::int32_t b;
        };
        std::map<std::pair<std::int32_t, std::int32_t>, std::vector<EF>> emap;
        for (std::size_t ti = 0; ti < manifold_tris.size(); ++ti) {
            const auto& t = manifold_tris[ti];
            const std::array<std::pair<std::int32_t, std::int32_t>, 3> es = {{
                {t.i0, t.i1},
                {t.i1, t.i2},
                {t.i2, t.i0},
            }};
            for (const auto& [ea, eb] : es) {
                emap[{std::min(ea, eb), std::max(ea, eb)}].push_back({ti, ea, eb});
            }
        }
        for (const auto& [k, list] : emap) {
            (void)k;
            if (list.size() == 2 && list[0].a == list[1].b && list[0].b == list[1].a) {
                adj[list[0].ti].push_back(list[1].ti);
                adj[list[1].ti].push_back(list[0].ti);
            }
        }
    }

    struct Component {
        std::vector<std::size_t> tri_indices;
        double mean_z{0.0};
        double total_area{0.0};
    };
    std::vector<Component> components;
    std::vector<bool> visited(manifold_tris.size(), false);
    for (std::size_t start = 0; start < manifold_tris.size(); ++start) {
        if (visited[start]) {
            continue;
        }
        Component comp;
        std::queue<std::size_t> q;
        q.push(start);
        visited[start] = true;
        double sum_z = 0.0;
        while (!q.empty()) {
            const std::size_t cur = q.front();
            q.pop();
            comp.tri_indices.push_back(cur);
            const auto& t = manifold_tris[cur];
            comp.total_area += t.area_xy;
            sum_z += (welded[static_cast<std::size_t>(t.i0)].z +
                      welded[static_cast<std::size_t>(t.i1)].z +
                      welded[static_cast<std::size_t>(t.i2)].z) /
                     3.0;
            for (const std::size_t nxt : adj[cur]) {
                if (!visited[nxt]) {
                    visited[nxt] = true;
                    q.push(nxt);
                }
            }
        }
        comp.mean_z = sum_z / static_cast<double>(comp.tri_indices.size());
        components.push_back(std::move(comp));
    }

    // Sort components deterministically by ascending mean_z, then descending area.
    std::sort(
        components.begin(),
        components.end(),
        [](const Component& a, const Component& b) {
            if (std::abs(a.mean_z - b.mean_z) > 1e-6) {
                return a.mean_z < b.mean_z;
            }
            return a.total_area > b.total_area;
        }
    );

    // Precompute all triangle 2D AABBs for fast overlap detection.
    std::vector<Aabb2D> all_tri_boxes(manifold_tris.size());
    for (std::size_t i = 0; i < manifold_tris.size(); ++i) {
        all_tri_boxes[i] = tri_aabb_2d(welded, manifold_tris[i]);
    }

    struct Layer {
        std::vector<std::size_t> tri_indices;
        std::vector<Aabb2D> tri_boxes;
        Bvh2D bvh;
        double mean_z{0.0};
    };
    std::vector<Layer> layers;

    auto component_self_overlaps = [&](const std::vector<std::size_t>& tris) {
        if (tris.size() <= 1) {
            return false;
        }
        std::vector<Aabb2D> boxes;
        boxes.reserve(tris.size());
        for (const std::size_t ti : tris) {
            boxes.push_back(all_tri_boxes[ti]);
        }
        Bvh2D bvh;
        bvh.build(boxes, 4);
        bool overlap = false;
        for (std::size_t i = 0; i < tris.size() && !overlap; ++i) {
            bvh.query_aabb(boxes[i], -1e-7, [&](std::uint32_t j_u32) {
                if (overlap || j_u32 <= i) {
                    return;
                }
                if (triangles_overlap_2d_strict(
                        welded, manifold_tris[tris[i]], manifold_tris[tris[j_u32]]
                    )) {
                    overlap = true;
                }
            });
        }
        return overlap;
    };

    auto place_triangles_into_layers = [&](const std::vector<std::size_t>& tris) {
        // Try to place the whole group into the first non-overlapping existing layer.
        for (auto& layer : layers) {
            bool conflicts = false;
            for (const std::size_t ti : tris) {
                layer.bvh.query_aabb(all_tri_boxes[ti], -1e-7, [&](std::uint32_t existing_pos) {
                    if (conflicts) {
                        return;
                    }
                    const std::size_t other_ti = layer.tri_indices[existing_pos];
                    if (triangles_overlap_2d_strict(
                            welded, manifold_tris[ti], manifold_tris[other_ti]
                        )) {
                        conflicts = true;
                    }
                });
                if (conflicts) {
                    break;
                }
            }
            if (!conflicts) {
                for (const std::size_t ti : tris) {
                    layer.tri_indices.push_back(ti);
                    layer.tri_boxes.push_back(all_tri_boxes[ti]);
                }
                layer.bvh.build(layer.tri_boxes, 4);
                return;
            }
        }
        Layer fresh;
        fresh.tri_indices = tris;
        fresh.tri_boxes.reserve(tris.size());
        for (const std::size_t ti : tris) {
            fresh.tri_boxes.push_back(all_tri_boxes[ti]);
        }
        fresh.bvh.build(fresh.tri_boxes, 4);
        layers.push_back(std::move(fresh));
    };

    for (const auto& comp : components) {
        if (!component_self_overlaps(comp.tri_indices)) {
            place_triangles_into_layers(comp.tri_indices);
        } else {
            report.warnings.push_back(
                "Connected mesh component self-overlaps in XY; partitioned into separate 2.5D layers"
            );
            for (const std::size_t ti : comp.tri_indices) {
                place_triangles_into_layers({ti});
            }
        }
    }

    // Sort layers deterministically by ascending mean_z.
    for (auto& layer : layers) {
        double sum_z = 0.0;
        for (const std::size_t ti : layer.tri_indices) {
            const auto& t = manifold_tris[ti];
            sum_z += (welded[static_cast<std::size_t>(t.i0)].z +
                      welded[static_cast<std::size_t>(t.i1)].z +
                      welded[static_cast<std::size_t>(t.i2)].z) /
                     3.0;
        }
        layer.mean_z = sum_z / static_cast<double>(layer.tri_indices.size());
    }
    std::sort(
        layers.begin(),
        layers.end(),
        [](const Layer& a, const Layer& b) { return a.mean_z < b.mean_z; }
    );

    // 6. Hertel-Mehlhorn convex merging & compaction per layer.
    PreparedSurfaceBatchData batch;
    batch.surfaces.reserve(layers.size());
    for (std::size_t li = 0; li < layers.size(); ++li) {
        std::vector<Tri3> layer_tris;
        layer_tris.reserve(layers[li].tri_indices.size());
        for (const std::size_t ti : layers[li].tri_indices) {
            layer_tris.push_back(manifold_tris[ti]);
        }
        const std::string sid =
            layers.size() == 1
                ? std::string(base_surface_id)
                : (std::string(base_surface_id) + "__layer_" + std::to_string(li));
        PreparedNavSurfaceData surf = merge_layer_and_compact(sid, welded, layer_tris, config);
        report.output_polygons += surf.polygons.size();
        report.boundary_edges += surf.boundary_edge_count;
        batch.surfaces.push_back(std::move(surf));
    }
    report.output_surfaces = batch.surfaces.size();
    batch.report = std::move(report);
    return batch;
}

PreparedSurfaceBatchData bake_from_polygons(
    std::string_view surface_id,
    const std::vector<math::Vec2>& exterior_xy,
    const std::vector<std::vector<math::Vec2>>& holes_xy,
    double elevation_z,
    const PrepConfig& config
) {
    if (surface_id.empty()) {
        throw std::invalid_argument("surface_id must be non-empty");
    }
    if (!std::isfinite(elevation_z)) {
        throw std::invalid_argument("elevation_z must be finite");
    }
    validate_prep_config(config);

    std::vector<math::Vec2> ext =
        simplify_ring_2d(exterior_xy, config.ring_simplify_eps_m, "Exterior ring");
    const double ext_area = ring_signed_area_2d(ext);
    if (std::abs(ext_area) <= config.min_triangle_area_m2) {
        throw std::invalid_argument("Exterior ring has near-zero area");
    }
    if (ext_area < 0.0) {
        std::reverse(ext.begin(), ext.end());
    }
    if (ring_self_intersects_2d(ext)) {
        throw std::invalid_argument("Exterior ring is self-intersecting");
    }

    std::vector<std::vector<math::Vec2>> holes;
    holes.reserve(holes_xy.size());
    for (std::size_t hi = 0; hi < holes_xy.size(); ++hi) {
        const std::string hlabel = "Hole ring " + std::to_string(hi);
        std::vector<math::Vec2> hole =
            simplify_ring_2d(holes_xy[hi], config.ring_simplify_eps_m, hlabel);
        const double h_area = ring_signed_area_2d(hole);
        if (std::abs(h_area) <= config.min_triangle_area_m2) {
            throw std::invalid_argument(hlabel + " has near-zero area");
        }
        if (h_area > 0.0) {
            std::reverse(hole.begin(), hole.end());  // Holes are CW.
        }
        if (ring_self_intersects_2d(hole)) {
            throw std::invalid_argument(hlabel + " is self-intersecting");
        }
        if (rings_intersect_2d(ext, hole)) {
            throw std::invalid_argument(hlabel + " intersects the exterior ring");
        }
        if (!point_strictly_inside_ring_2d(hole[0], ext)) {
            throw std::invalid_argument(hlabel + " lies outside the exterior ring");
        }
        for (std::size_t hj = 0; hj < holes.size(); ++hj) {
            if (rings_intersect_2d(holes[hj], hole)) {
                throw std::invalid_argument(
                    hlabel + " intersects hole ring " + std::to_string(hj)
                );
            }
            if (point_strictly_inside_ring_2d(hole[0], holes[hj]) ||
                point_strictly_inside_ring_2d(holes[hj][0], hole)) {
                throw std::invalid_argument(
                    hlabel + " is nested inside or encloses hole ring " + std::to_string(hj)
                );
            }
        }
        holes.push_back(std::move(hole));
    }

    // Build mapbox::earcut input rings and matching flat 3D vertex array.
    using Point2 = std::array<double, 2>;
    std::vector<std::vector<Point2>> earcut_rings;
    earcut_rings.reserve(1 + holes.size());
    std::vector<math::Vec3> flat_vertices;

    {
        std::vector<Point2> ext_pts;
        ext_pts.reserve(ext.size());
        for (const auto& p : ext) {
            ext_pts.push_back({p.x, p.y});
            flat_vertices.push_back({p.x, p.y, elevation_z});
        }
        earcut_rings.push_back(std::move(ext_pts));
    }
    for (const auto& h : holes) {
        std::vector<Point2> h_pts;
        h_pts.reserve(h.size());
        for (const auto& p : h) {
            h_pts.push_back({p.x, p.y});
            flat_vertices.push_back({p.x, p.y, elevation_z});
        }
        earcut_rings.push_back(std::move(h_pts));
    }

    const std::vector<std::uint32_t> tri_indices = mapbox::earcut<std::uint32_t>(earcut_rings);
    if (tri_indices.size() < 3 || (tri_indices.size() % 3) != 0) {
        throw std::invalid_argument("earcut triangulation produced no valid triangles");
    }

    std::vector<Tri3> tris;
    tris.reserve(tri_indices.size() / 3);
    PrepReport report;
    report.input_rings = 1 + holes.size();
    report.input_triangles = tri_indices.size() / 3;
    report.welded_vertices = flat_vertices.size();

    for (std::size_t k = 0; k < tri_indices.size(); k += 3) {
        auto a = static_cast<std::int32_t>(tri_indices[k]);
        auto b = static_cast<std::int32_t>(tri_indices[k + 1]);
        auto c = static_cast<std::int32_t>(tri_indices[k + 2]);
        const auto& va = flat_vertices[static_cast<std::size_t>(a)];
        const auto& vb = flat_vertices[static_cast<std::size_t>(b)];
        const auto& vc = flat_vertices[static_cast<std::size_t>(c)];
        const double area2 = math::cross_z(vb.xy() - va.xy(), vc.xy() - va.xy());
        const double area_xy = 0.5 * std::abs(area2);
        const double max_edge = std::max({
            math::distance_2d(va.xy(), vb.xy()),
            math::distance_2d(vb.xy(), vc.xy()),
            math::distance_2d(vc.xy(), va.xy()),
        });
        const double min_altitude = max_edge > 1e-12 ? (2.0 * area_xy / max_edge) : 0.0;
        if (area_xy <= config.min_triangle_area_m2 || min_altitude <= 1e-6) {
            report.dropped_degenerate_triangles += 1;
            continue;
        }
        if (area2 < 0.0) {
            std::swap(b, c);
        }
        tris.push_back({a, b, c, {0.0, 0.0, 1.0}, area_xy});
    }

    if (tris.empty()) {
        throw std::invalid_argument("bake_from_polygons yielded no non-degenerate triangles");
    }

    PreparedNavSurfaceData surf =
        merge_layer_and_compact(std::string(surface_id), flat_vertices, tris, config);
    report.output_surfaces = 1;
    report.output_polygons = surf.polygons.size();
    report.boundary_edges = surf.boundary_edge_count;

    PreparedSurfaceBatchData batch;
    batch.surfaces.push_back(std::move(surf));
    batch.report = std::move(report);
    return batch;
}

std::vector<BottleneckData> detect_bottlenecks(
    const NavMesh& mesh,
    std::string_view surface_id,
    double max_width_m,
    double planning_radius_m,
    double staging_offset_m,
    std::string_view id_prefix,
    double min_width_m
) {
    if (!std::isfinite(max_width_m) || max_width_m <= 0.0) {
        throw std::invalid_argument("max_width_m must be positive and finite");
    }
    if (!std::isfinite(min_width_m) || min_width_m < 0.0 || min_width_m > max_width_m) {
        throw std::invalid_argument("min_width_m must be finite and satisfy 0 <= min_width_m <= max_width_m");
    }
    if (!std::isfinite(planning_radius_m) || planning_radius_m <= 0.0) {
        throw std::invalid_argument("planning_radius_m must be positive and finite");
    }
    if (!std::isfinite(staging_offset_m) || staging_offset_m <= 0.0) {
        throw std::invalid_argument("staging_offset_m must be positive and finite");
    }
    const auto surf_idx = mesh.find_surface_index(surface_id);
    if (!surf_idx.has_value()) {
        throw std::invalid_argument("Unknown surface id: " + std::string(surface_id));
    }
    const auto& surf = mesh.surface(*surf_idx);

    // Compute average outward wall normal at every boundary vertex + weighted boundary graph.
    std::vector<math::Vec2> vertex_wall_normal(surf.vertices.size(), {0.0, 0.0});
    std::vector<std::vector<std::pair<std::int32_t, double>>> boundary_adj(surf.vertices.size());
    std::set<std::pair<std::int32_t, std::int32_t>> boundary_edge_pairs;
    for (const auto& be : surf.boundary_edges) {
        vertex_wall_normal[static_cast<std::size_t>(be.a_index)] =
            vertex_wall_normal[static_cast<std::size_t>(be.a_index)] + be.outward_normal_xy;
        vertex_wall_normal[static_cast<std::size_t>(be.b_index)] =
            vertex_wall_normal[static_cast<std::size_t>(be.b_index)] + be.outward_normal_xy;
        const double blen = math::distance_2d(be.a.xy(), be.b.xy());
        boundary_adj[static_cast<std::size_t>(be.a_index)].push_back({be.b_index, blen});
        boundary_adj[static_cast<std::size_t>(be.b_index)].push_back({be.a_index, blen});
        boundary_edge_pairs.insert(
            {std::min(be.a_index, be.b_index), std::max(be.a_index, be.b_index)}
        );
    }
    for (auto& vn : vertex_wall_normal) {
        vn = math::normalized_or_zero(vn);
    }

    // Bounded Dijkstra along boundary edges: returns true if a boundary walk shorter than limit exists
    // (which identifies a local convex corner rather than a true doorway or island choke).
    const auto has_short_boundary_walk = [&](std::int32_t start, std::int32_t goal, double limit) {
        using Entry = std::pair<double, std::int32_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
        std::unordered_map<std::int32_t, double> dist;
        dist[start] = 0.0;
        pq.push({0.0, start});
        while (!pq.empty()) {
            const auto [d, cur] = pq.top();
            pq.pop();
            if (d > limit) {
                return false;
            }
            if (cur == goal) {
                return true;
            }
            if (d > dist[cur] + 1e-12) {
                continue;
            }
            for (const auto& [nxt, w] : boundary_adj[static_cast<std::size_t>(cur)]) {
                const double nd = d + w;
                if (nd <= limit) {
                    const auto it = dist.find(nxt);
                    if (it == dist.end() || nd < it->second - 1e-12) {
                        dist[nxt] = nd;
                        pq.push({nd, nxt});
                    }
                }
            }
        }
        return false;
    };

    struct ConstrictedEdge {
        std::int32_t u{0};
        std::int32_t v{0};
        math::Vec3 pu{};
        math::Vec3 pv{};
        math::Vec3 mid{};
        double width_m{0.0};
    };
    std::vector<ConstrictedEdge> edges;
    std::set<std::pair<std::int32_t, std::int32_t>> seen_edges;

    for (std::size_t pi = 0; pi < surf.polygons.size(); ++pi) {
        const auto& poly = surf.polygons[pi];
        const std::size_t n = poly.vertex_indices.size();
        for (std::size_t e = 0; e < n; ++e) {
            if (poly.neighbors[e] < 0) {
                continue;  // Only internal shared edges.
            }
            const std::int32_t u = poly.vertex_indices[e];
            const std::int32_t v = poly.vertex_indices[(e + 1) % n];
            const auto key = std::make_pair(std::min(u, v), std::max(u, v));
            if (!seen_edges.insert(key).second) {
                continue;
            }
            // Both endpoints must sit on boundary walls, not joined by a single boundary edge.
            if (surf.vertex_clearances_m[static_cast<std::size_t>(u)] > 1e-6 ||
                surf.vertex_clearances_m[static_cast<std::size_t>(v)] > 1e-6) {
                continue;
            }
            if (boundary_edge_pairs.contains(key)) {
                continue;
            }
            const auto& pu = surf.vertices[static_cast<std::size_t>(u)];
            const auto& pv = surf.vertices[static_cast<std::size_t>(v)];
            const double edge_len = math::distance_2d(pu.xy(), pv.xy());
            if (edge_len <= 1e-6) {
                continue;
            }
            // Allow diagonal edges spanning a narrow tunnel up to 2x max_width_m if midpoint clearance confirms constriction.
            const double eff_width = std::min(edge_len, 2.0 * poly.edge_clearances_m[e]);
            if (eff_width <= 1e-6 || eff_width > max_width_m + 1e-9 ||
                edge_len > 2.5 * max_width_m + 1e-9) {
                continue;
            }
            const math::Vec2 edge_dir = math::normalized_or_zero(pv.xy() - pu.xy());
            const double cap_u =
                math::dot(vertex_wall_normal[static_cast<std::size_t>(u)], edge_dir * -1.0);
            const double cap_v =
                math::dot(vertex_wall_normal[static_cast<std::size_t>(v)], edge_dir);
            const double n_dot = math::dot(
                vertex_wall_normal[static_cast<std::size_t>(u)],
                vertex_wall_normal[static_cast<std::size_t>(v)]
            );
            const bool opposing_walls = (n_dot < -0.25) || (cap_u > 0.2 && cap_v > 0.2);
            if (!opposing_walls) {
                continue;
            }
            // Reject local convex room corners where the boundary loops directly around the corner.
            if (has_short_boundary_walk(u, v, 2.5 * edge_len)) {
                continue;
            }

            // Refine diagonal tunnel edges to the true orthogonal wall-to-wall pinch through midpoint.
            math::Vec3 pin_a = pu;
            math::Vec3 pin_b = pv;
            double pin_width = edge_len;
            const math::Vec3 mid_pt = (pu + pv) * 0.5;
            const auto clr = query_clearance(mesh, mid_pt, surf.id);
            if (clr.inside && clr.signed_clearance_m > 1e-6 &&
                2.0 * clr.signed_clearance_m < edge_len - 1e-4) {
                const math::Vec2 opp_dir = clr.outward_normal_xy * -1.0;
                // Find nearest boundary edge hit along ray mid_pt.xy() + t * opp_dir (t > 0).
                double best_t = std::numeric_limits<double>::infinity();
                math::Vec2 hit_xy{};
                for (const auto& be : surf.boundary_edges) {
                    const math::Vec2 e_vec = be.b.xy() - be.a.xy();
                    const double denom = math::cross_z(opp_dir, e_vec);
                    if (std::abs(denom) <= 1e-12) {
                        continue;
                    }
                    const math::Vec2 diff = be.a.xy() - mid_pt.xy();
                    const double t = math::cross_z(diff, e_vec) / denom;
                    const double s = math::cross_z(diff, opp_dir) / denom;
                    if (t > 1e-6 && s >= -1e-6 && s <= 1.0 + 1e-6 && t < best_t) {
                        best_t = t;
                        hit_xy = mid_pt.xy() + opp_dir * t;
                    }
                }
                if (std::isfinite(best_t)) {
                    const double orth_w = clr.signed_clearance_m + best_t;
                    if (orth_w < pin_width) {
                        pin_a = {clr.nearest_boundary_xy.x, clr.nearest_boundary_xy.y, mid_pt.z};
                        pin_b = {hit_xy.x, hit_xy.y, mid_pt.z};
                        pin_width = orth_w;
                    }
                }
            }

            if (pin_width > max_width_m + 1e-9 || pin_width + 1e-9 < min_width_m) {
                continue;
            }
            edges.push_back({u, v, pin_a, pin_b, (pin_a + pin_b) * 0.5, pin_width});
        }
    }

    if (edges.empty()) {
        return {};
    }

    // Cluster nearby constricted edges (e.g. both ends and diagonal of a doorway tunnel).
    const double cluster_radius = std::max(max_width_m, 1.5);
    std::vector<bool> visited(edges.size(), false);
    std::vector<BottleneckData> results;

    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (visited[i]) {
            continue;
        }
        std::vector<std::size_t> cluster;
        std::queue<std::size_t> q;
        q.push(i);
        visited[i] = true;
        while (!q.empty()) {
            const std::size_t cur = q.front();
            q.pop();
            cluster.push_back(cur);
            for (std::size_t j = 0; j < edges.size(); ++j) {
                if (visited[j]) {
                    continue;
                }
                if (math::distance_2d(edges[cur].mid.xy(), edges[j].mid.xy()) <= cluster_radius) {
                    visited[j] = true;
                    q.push(j);
                }
            }
        }

        // Select narrowest edge in cluster (preferring the edge closest to the cluster centroid on ties).
        math::Vec2 cluster_center{0.0, 0.0};
        for (const std::size_t idx : cluster) {
            cluster_center = cluster_center + edges[idx].mid.xy();
        }
        cluster_center = cluster_center / static_cast<double>(cluster.size());

        std::size_t best_idx = cluster[0];
        for (const std::size_t idx : cluster) {
            const double dw = edges[idx].width_m - edges[best_idx].width_m;
            if (dw < -1e-6) {
                best_idx = idx;
            } else if (std::abs(dw) <= 1e-6) {
                const double d_idx = math::distance_2d(edges[idx].mid.xy(), cluster_center);
                const double d_best = math::distance_2d(edges[best_idx].mid.xy(), cluster_center);
                if (d_idx < d_best) {
                    best_idx = idx;
                }
            }
        }

        const auto& chosen = edges[best_idx];
        math::Vec3 p_left = chosen.pu;
        math::Vec3 p_right = chosen.pv;
        // Canonicalize endpoint order deterministically.
        if (p_right.x < p_left.x - 1e-9 ||
            (std::abs(p_right.x - p_left.x) <= 1e-9 && p_right.y < p_left.y)) {
            std::swap(p_left, p_right);
        }

        const math::Vec2 dir = math::normalized_or_zero(p_right.xy() - p_left.xy());
        const math::Vec2 perp{-dir.y, dir.x};

        const auto find_staging_point = [&](double sign) -> math::Vec3 {
            const std::array<double, 4> scales = {1.0, 0.75, 0.5, 0.25};
            for (const double s : scales) {
                const math::Vec2 cand_xy = chosen.mid.xy() + perp * (sign * staging_offset_m * s);
                const auto loc = locate_surface(mesh, {cand_xy.x, cand_xy.y, chosen.mid.z}, surf.id);
                if (loc.on_surface) {
                    return {cand_xy.x, cand_xy.y, loc.elevation_z};
                }
            }
            const math::Vec2 fallback = chosen.mid.xy() + perp * (sign * 0.1);
            return {fallback.x, fallback.y, chosen.mid.z};
        };

        const double min_passable_width = 2.0 * planning_radius_m;
        const std::int32_t lane_cap =
            chosen.width_m + 1e-9 < min_passable_width
                ? 0
                : std::max<std::int32_t>(
                      1, static_cast<std::int32_t>(std::floor((chosen.width_m + 1e-9) / min_passable_width))
                  );

        BottleneckData bn;
        bn.surface_id = surf.id;
        bn.surface_index = *surf_idx;
        bn.kind = "doorway";
        bn.cross_section = {p_left, p_right};
        bn.width_m = chosen.width_m;
        bn.lane_capacity = lane_cap;
        bn.has_staging_points = true;
        bn.staging_points = {find_staging_point(1.0), find_staging_point(-1.0)};
        bn.allowed = (lane_cap > 0);
        results.push_back(std::move(bn));
    }

    std::sort(
        results.begin(),
        results.end(),
        [](const BottleneckData& a, const BottleneckData& b) {
            const math::Vec2 ma = (a.cross_section[0].xy() + a.cross_section[1].xy()) * 0.5;
            const math::Vec2 mb = (b.cross_section[0].xy() + b.cross_section[1].xy()) * 0.5;
            if (std::abs(ma.x - mb.x) > 1e-6) {
                return ma.x < mb.x;
            }
            if (std::abs(ma.y - mb.y) > 1e-6) {
                return ma.y < mb.y;
            }
            return a.width_m < b.width_m;
        }
    );

    const std::string prefix = id_prefix.empty() ? "bottleneck" : std::string(id_prefix);
    for (std::size_t idx = 0; idx < results.size(); ++idx) {
        results[idx].id = prefix + "_" + std::to_string(idx);
    }
    return results;
}

}  // namespace gen_crowds::nav
