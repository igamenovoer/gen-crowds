#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace gen_crowds::math {

struct Vec2 {
    double x{0.0};
    double y{0.0};

    constexpr Vec2 operator+(const Vec2& rhs) const noexcept { return {x + rhs.x, y + rhs.y}; }
    constexpr Vec2 operator-(const Vec2& rhs) const noexcept { return {x - rhs.x, y - rhs.y}; }
    constexpr Vec2 operator*(double s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(double s) const noexcept { return {x / s, y / s}; }
};

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    constexpr Vec2 xy() const noexcept { return {x, y}; }
    constexpr Vec3 operator+(const Vec3& rhs) const noexcept {
        return {x + rhs.x, y + rhs.y, z + rhs.z};
    }
    constexpr Vec3 operator-(const Vec3& rhs) const noexcept {
        return {x - rhs.x, y - rhs.y, z - rhs.z};
    }
    constexpr Vec3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};

inline bool is_finite(const Vec2& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

inline bool is_finite(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

constexpr double dot(const Vec2& a, const Vec2& b) noexcept { return a.x * b.x + a.y * b.y; }

constexpr double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

constexpr double cross_z(const Vec2& a, const Vec2& b) noexcept { return a.x * b.y - a.y * b.x; }

constexpr double norm_sq(const Vec2& v) noexcept { return dot(v, v); }

constexpr double norm_sq(const Vec3& v) noexcept { return dot(v, v); }

inline double norm(const Vec2& v) noexcept { return std::sqrt(norm_sq(v)); }

inline double norm(const Vec3& v) noexcept { return std::sqrt(norm_sq(v)); }

inline Vec3 normalized_or_up(const Vec3& v, double eps = 1e-12) noexcept {
    const double len = norm(v);
    if (len <= eps) {
        return {0.0, 0.0, 1.0};
    }
    return {v.x / len, v.y / len, v.z / len};
}

inline double distance_2d(const Vec2& a, const Vec2& b) noexcept { return norm(b - a); }

inline double distance_3d(const Vec3& a, const Vec3& b) noexcept {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double dz = b.z - a.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline Vec2 normalized_or_zero(const Vec2& v, double eps = 1e-12) noexcept {
    const double len = norm(v);
    if (len <= eps) {
        return {0.0, 0.0};
    }
    return {v.x / len, v.y / len};
}

inline double wrap_angle(double radians) noexcept {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    double wrapped = std::fmod(radians + std::numbers::pi, kTwoPi);
    if (wrapped < 0.0) {
        wrapped += kTwoPi;
    }
    return wrapped - std::numbers::pi;
}

inline Vec2 closest_point_on_segment_2d(const Vec2& p, const Vec2& a, const Vec2& b) noexcept {
    const Vec2 ab = b - a;
    const double ab_sq = norm_sq(ab);
    if (ab_sq <= 1e-24) {
        return a;
    }
    const double t = std::clamp(dot(p - a, ab) / ab_sq, 0.0, 1.0);
    return a + ab * t;
}

inline double point_segment_distance_2d(const Vec2& p, const Vec2& a, const Vec2& b) noexcept {
    return distance_2d(p, closest_point_on_segment_2d(p, a, b));
}

inline bool segments_intersect_2d(
    const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d, double eps = 1e-12
) noexcept {
    const auto orient = [](const Vec2& p, const Vec2& q, const Vec2& r) noexcept {
        return cross_z(q - p, r - p);
    };
    const auto on_segment = [eps](const Vec2& p, const Vec2& q, const Vec2& r) noexcept {
        return q.x <= std::max(p.x, r.x) + eps && q.x + eps >= std::min(p.x, r.x) &&
               q.y <= std::max(p.y, r.y) + eps && q.y + eps >= std::min(p.y, r.y);
    };
    const double o1 = orient(a, b, c);
    const double o2 = orient(a, b, d);
    const double o3 = orient(c, d, a);
    const double o4 = orient(c, d, b);

    if (((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
        ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))) {
        return true;
    }
    if (std::abs(o1) <= eps && on_segment(a, c, b)) return true;
    if (std::abs(o2) <= eps && on_segment(a, d, b)) return true;
    if (std::abs(o3) <= eps && on_segment(c, a, d)) return true;
    if (std::abs(o4) <= eps && on_segment(c, b, d)) return true;
    return false;
}

inline double segment_segment_distance_2d(
    const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d
) noexcept {
    if (segments_intersect_2d(a, b, c, d)) {
        return 0.0;
    }
    return std::min({
        point_segment_distance_2d(a, c, d),
        point_segment_distance_2d(b, c, d),
        point_segment_distance_2d(c, a, b),
        point_segment_distance_2d(d, a, b),
    });
}

struct Barycentric2D {
    bool inside{false};
    double w0{0.0};
    double w1{0.0};
    double w2{0.0};
};

inline Barycentric2D triangle_barycentric_2d(
    const Vec2& p, const Vec2& a, const Vec2& b, const Vec2& c, double eps = 1e-9
) noexcept {
    const double denom = cross_z(b - a, c - a);
    if (std::abs(denom) <= 1e-18) {
        return {};
    }
    const double inv = 1.0 / denom;
    const double w1 = cross_z(p - a, c - a) * inv;
    const double w2 = cross_z(b - a, p - a) * inv;
    const double w0 = 1.0 - w1 - w2;
    const bool inside = (w0 >= -eps) && (w1 >= -eps) && (w2 >= -eps);
    return {inside, w0, w1, w2};
}

inline Vec2 closest_point_on_triangle_2d(
    const Vec2& p, const Vec2& a, const Vec2& b, const Vec2& c
) noexcept {
    const auto bary = triangle_barycentric_2d(p, a, b, c);
    if (bary.inside) {
        return p;
    }
    const std::array<Vec2, 3> candidates = {
        closest_point_on_segment_2d(p, a, b),
        closest_point_on_segment_2d(p, b, c),
        closest_point_on_segment_2d(p, c, a),
    };
    Vec2 best = candidates[0];
    double best_d2 = norm_sq(p - best);
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const double d2 = norm_sq(p - candidates[i]);
        if (d2 < best_d2) {
            best_d2 = d2;
            best = candidates[i];
        }
    }
    return best;
}

}  // namespace gen_crowds::math
