#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "gen_crowds/math/vec.hpp"

namespace gen_crowds::nav {

struct Aabb2D {
    double min_x{std::numeric_limits<double>::infinity()};
    double min_y{std::numeric_limits<double>::infinity()};
    double max_x{-std::numeric_limits<double>::infinity()};
    double max_y{-std::numeric_limits<double>::infinity()};

    void expand(const math::Vec2& p) noexcept {
        min_x = std::min(min_x, p.x);
        min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x);
        max_y = std::max(max_y, p.y);
    }

    void expand(const Aabb2D& other) noexcept {
        min_x = std::min(min_x, other.min_x);
        min_y = std::min(min_y, other.min_y);
        max_x = std::max(max_x, other.max_x);
        max_y = std::max(max_y, other.max_y);
    }

    math::Vec2 centroid() const noexcept {
        return {0.5 * (min_x + max_x), 0.5 * (min_y + max_y)};
    }

    bool contains(const math::Vec2& p, double eps = 1e-9) const noexcept {
        return p.x >= min_x - eps && p.x <= max_x + eps && p.y >= min_y - eps && p.y <= max_y + eps;
    }

    bool intersects(const Aabb2D& other, double eps = 0.0) const noexcept {
        return !(max_x + eps < other.min_x || other.max_x + eps < min_x ||
                 max_y + eps < other.min_y || other.max_y + eps < min_y);
    }

    double distance_sq(const math::Vec2& p) const noexcept {
        double dx = 0.0;
        if (p.x < min_x) {
            dx = min_x - p.x;
        } else if (p.x > max_x) {
            dx = p.x - max_x;
        }
        double dy = 0.0;
        if (p.y < min_y) {
            dy = min_y - p.y;
        } else if (p.y > max_y) {
            dy = p.y - max_y;
        }
        return dx * dx + dy * dy;
    }

    bool intersects_segment(const math::Vec2& a, const math::Vec2& b) const noexcept {
        double t_min = 0.0;
        double t_max = 1.0;
        const double dx = b.x - a.x;
        if (std::abs(dx) <= 1e-18) {
            if (a.x < min_x || a.x > max_x) {
                return false;
            }
        } else {
            const double inv_dx = 1.0 / dx;
            double t1 = (min_x - a.x) * inv_dx;
            double t2 = (max_x - a.x) * inv_dx;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            t_min = std::max(t_min, t1);
            t_max = std::min(t_max, t2);
            if (t_min > t_max) {
                return false;
            }
        }

        const double dy = b.y - a.y;
        if (std::abs(dy) <= 1e-18) {
            if (a.y < min_y || a.y > max_y) {
                return false;
            }
        } else {
            const double inv_dy = 1.0 / dy;
            double t1 = (min_y - a.y) * inv_dy;
            double t2 = (max_y - a.y) * inv_dy;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            t_min = std::max(t_min, t1);
            t_max = std::min(t_max, t2);
            if (t_min > t_max) {
                return false;
            }
        }
        return true;
    }

    double segment_distance_sq(const math::Vec2& a, const math::Vec2& b) const noexcept {
        if (intersects_segment(a, b)) {
            return 0.0;
        }
        double best = std::min(distance_sq(a), distance_sq(b));
        const math::Vec2 corners[4] = {
            {min_x, min_y},
            {max_x, min_y},
            {max_x, max_y},
            {min_x, max_y},
        };
        for (const auto& c : corners) {
            const math::Vec2 closest = math::closest_point_on_segment_2d(c, a, b);
            const double d2 = math::norm_sq(c - closest);
            if (d2 < best) {
                best = d2;
            }
        }
        return best;
    }
};

class Bvh2D {
public:
    struct Node {
        Aabb2D bounds{};
        std::uint32_t left_or_first{0};
        std::uint32_t right{0};
        std::uint32_t count{0};

        bool is_leaf() const noexcept { return count > 0; }
    };

    void clear() noexcept {
        nodes_.clear();
        indices_.clear();
    }

    bool empty() const noexcept { return nodes_.empty(); }

    std::size_t node_count() const noexcept { return nodes_.size(); }

    void build(const std::vector<Aabb2D>& item_bounds, std::size_t leaf_size = 4) {
        clear();
        if (item_bounds.empty()) {
            return;
        }
        const std::size_t effective_leaf = std::max<std::size_t>(1, leaf_size);
        indices_.resize(item_bounds.size());
        std::iota(indices_.begin(), indices_.end(), static_cast<std::uint32_t>(0));
        nodes_.reserve(2 * item_bounds.size());
        build_recursive(item_bounds, 0, item_bounds.size(), effective_leaf);
    }

    template <typename Visitor>
    void query_point(const math::Vec2& p, double eps, Visitor&& visit) const {
        if (nodes_.empty()) {
            return;
        }
        std::uint32_t stack[128];
        std::size_t sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Node& node = nodes_[stack[--sp]];
            if (!node.bounds.contains(p, eps)) {
                continue;
            }
            if (node.is_leaf()) {
                for (std::uint32_t i = 0; i < node.count; ++i) {
                    visit(indices_[node.left_or_first + i]);
                }
            } else {
                stack[sp++] = node.right;
                stack[sp++] = node.left_or_first;
            }
        }
    }

    template <typename Visitor>
    void query_aabb(const Aabb2D& query_box, double eps, Visitor&& visit) const {
        if (nodes_.empty()) {
            return;
        }
        std::uint32_t stack[128];
        std::size_t sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Node& node = nodes_[stack[--sp]];
            if (!node.bounds.intersects(query_box, eps)) {
                continue;
            }
            if (node.is_leaf()) {
                for (std::uint32_t i = 0; i < node.count; ++i) {
                    visit(indices_[node.left_or_first + i]);
                }
            } else {
                stack[sp++] = node.right;
                stack[sp++] = node.left_or_first;
            }
        }
    }

    template <typename EvalFn>
    void query_nearest(const math::Vec2& p, double& best_dist_sq, EvalFn&& eval_item) const {
        if (nodes_.empty()) {
            return;
        }
        struct StackEntry {
            std::uint32_t node_idx;
            double dist_sq;
        };
        StackEntry stack[128];
        std::size_t sp = 0;
        const double root_d2 = nodes_[0].bounds.distance_sq(p);
        if (root_d2 <= best_dist_sq) {
            stack[sp++] = {0, root_d2};
        }
        while (sp > 0) {
            const StackEntry entry = stack[--sp];
            if (entry.dist_sq > best_dist_sq) {
                continue;
            }
            const Node& node = nodes_[entry.node_idx];
            if (node.is_leaf()) {
                for (std::uint32_t i = 0; i < node.count; ++i) {
                    eval_item(indices_[node.left_or_first + i], best_dist_sq);
                }
            } else {
                const std::uint32_t l = node.left_or_first;
                const std::uint32_t r = node.right;
                const double dl = nodes_[l].bounds.distance_sq(p);
                const double dr = nodes_[r].bounds.distance_sq(p);
                if (dl <= dr) {
                    if (dr <= best_dist_sq) {
                        stack[sp++] = {r, dr};
                    }
                    if (dl <= best_dist_sq) {
                        stack[sp++] = {l, dl};
                    }
                } else {
                    if (dl <= best_dist_sq) {
                        stack[sp++] = {l, dl};
                    }
                    if (dr <= best_dist_sq) {
                        stack[sp++] = {r, dr};
                    }
                }
            }
        }
    }

    template <typename EvalFn>
    void query_nearest_segment(
        const math::Vec2& a, const math::Vec2& b, double& best_dist_sq, EvalFn&& eval_item
    ) const {
        if (nodes_.empty()) {
            return;
        }
        struct StackEntry {
            std::uint32_t node_idx;
            double dist_sq;
        };
        StackEntry stack[128];
        std::size_t sp = 0;
        const double root_d2 = nodes_[0].bounds.segment_distance_sq(a, b);
        if (root_d2 <= best_dist_sq) {
            stack[sp++] = {0, root_d2};
        }
        while (sp > 0) {
            const StackEntry entry = stack[--sp];
            if (entry.dist_sq > best_dist_sq) {
                continue;
            }
            const Node& node = nodes_[entry.node_idx];
            if (node.is_leaf()) {
                for (std::uint32_t i = 0; i < node.count; ++i) {
                    eval_item(indices_[node.left_or_first + i], best_dist_sq);
                }
            } else {
                const std::uint32_t l = node.left_or_first;
                const std::uint32_t r = node.right;
                const double dl = nodes_[l].bounds.segment_distance_sq(a, b);
                const double dr = nodes_[r].bounds.segment_distance_sq(a, b);
                if (dl <= dr) {
                    if (dr <= best_dist_sq) {
                        stack[sp++] = {r, dr};
                    }
                    if (dl <= best_dist_sq) {
                        stack[sp++] = {l, dl};
                    }
                } else {
                    if (dl <= best_dist_sq) {
                        stack[sp++] = {l, dl};
                    }
                    if (dr <= best_dist_sq) {
                        stack[sp++] = {r, dr};
                    }
                }
            }
        }
    }

private:
    std::uint32_t build_recursive(
        const std::vector<Aabb2D>& item_bounds,
        std::size_t begin,
        std::size_t end,
        std::size_t leaf_size
    ) {
        const auto node_idx = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back({});

        Aabb2D bounds;
        Aabb2D centroid_bounds;
        for (std::size_t i = begin; i < end; ++i) {
            const Aabb2D& b = item_bounds[indices_[i]];
            bounds.expand(b);
            centroid_bounds.expand(b.centroid());
        }

        const std::size_t count = end - begin;
        if (count <= leaf_size) {
            nodes_[node_idx].bounds = bounds;
            nodes_[node_idx].left_or_first = static_cast<std::uint32_t>(begin);
            nodes_[node_idx].right = 0;
            nodes_[node_idx].count = static_cast<std::uint32_t>(count);
            return node_idx;
        }

        const double span_x = centroid_bounds.max_x - centroid_bounds.min_x;
        const double span_y = centroid_bounds.max_y - centroid_bounds.min_y;
        const bool split_x = (span_x >= span_y);
        const std::size_t mid = begin + count / 2;

        std::nth_element(
            indices_.begin() + static_cast<std::ptrdiff_t>(begin),
            indices_.begin() + static_cast<std::ptrdiff_t>(mid),
            indices_.begin() + static_cast<std::ptrdiff_t>(end),
            [&item_bounds, split_x](std::uint32_t a, std::uint32_t b) {
                const auto ca = item_bounds[a].centroid();
                const auto cb = item_bounds[b].centroid();
                return split_x ? (ca.x < cb.x) : (ca.y < cb.y);
            }
        );

        const std::uint32_t left_idx = build_recursive(item_bounds, begin, mid, leaf_size);
        const std::uint32_t right_idx = build_recursive(item_bounds, mid, end, leaf_size);
        nodes_[node_idx].bounds = bounds;
        nodes_[node_idx].left_or_first = left_idx;
        nodes_[node_idx].right = right_idx;
        nodes_[node_idx].count = 0;
        return node_idx;
    }

    std::vector<Node> nodes_;
    std::vector<std::uint32_t> indices_;
};

}  // namespace gen_crowds::nav
