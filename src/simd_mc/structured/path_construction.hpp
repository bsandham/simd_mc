#pragma once
#include "../core/simd_compat.hpp"
#include <array>
#include <cmath>
#include <utility>
#include <span>
#include <vector>

namespace simd_mc::structured::simd {

enum class PathConstruction { Chronological, BrownianBridge };

namespace detail_simd {
// Each entry holds standardised Brownian increments for two independent
// drivers. Asset correlation is applied later in evolve().
using Shocks = std::array<FloatV, 2>;

class PathPlan {
    struct Split { std::size_t left, mid; float a, b; };
    std::vector<Split> splits_;
    std::size_t dates_ = 0;
public:
    // Called after Phoenix has validated the positive increasing observation grid.
    PathPlan(std::span<const double> times, PathConstruction method) {
        if (method == PathConstruction::Chronological) return;
        dates_ = times.size();
        // Breadth first, so early Sobol coordinates determine coarse intervals.
        struct Interval { std::size_t lo, hi; };
        std::vector<Interval> queue{{0, dates_}};
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const auto [lo, hi] = queue[i];
            if (hi - lo <= 1) continue;
            const auto mid = (hi + lo) / 2;
            const auto time = [&](std::size_t j) { return j ? times[j-1] : 0.; };
            const double length = time(hi) - time(lo);
            splits_.push_back({lo, mid, float(std::sqrt((time(mid) - time(lo)) / length)),
                                       float(std::sqrt((time(hi) - time(mid)) / length))});
            queue.push_back({lo, mid});
            queue.push_back({mid, hi});
        }
    }

    std::size_t size() const noexcept { return dates_; }

    template<class Draw>
    void generate(std::span<Shocks> out, Draw&& draw) const {
        const auto [x, y] = draw(0);
        out[0] = {x, y};
        std::size_t k = 1;
        for (const auto& [lo, mid, a, b] : splits_) {
            const auto [x1, y1] = draw(k++);
            const Shocks z{x1, y1};
            // Split the parent increment with an orthogonal rotation.
            for (unsigned j = 0; j < 2; ++j) {
                const auto total = out[lo][j];
                out[mid][j] = FloatV(b) * total - FloatV(a) * z[j];
                out[lo][j] = FloatV(a) * total + FloatV(b) * z[j];
            }
        }
    }
};
} // namespace detail_simd
} // namespace simd_mc::structured::simd
