#pragma once
/// simd_mc/core/sim_config.hpp

#include <bit>
#include <cmath>
#include <thread>
#include <stdexcept>
#include <cstdint>

namespace simd_mc {

struct SimConfig {
    float initial_spot   = 100.0f;
    int   n_paths        = 100'000;
    int   n_steps        = 252;
    float T              = 1.0f;
    float risk_free_rate = 0.05f;
    int   n_threads      = 0;
    int   compaction_threshold = 0;  // 0 selects the calibrated default
    std::uint32_t seed   = 42;  // base RNG stream; chunk c uses seed + c * 1000003

    /// Reject configs that would silently price nothing or divide by zero.
    /// Called by price()/price_batch() before any simulation work, so a
    /// typo in the config fails loudly instead of returning empty results.
    /// The finiteness check inspects the exponent bits directly:
    /// std::isfinite can be optimised away under the library's -ffast-math
    /// flags (the pattern used in structured/products.hpp).
    static bool finite(float x) {
        return (std::bit_cast<std::uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
    }
    void validate() const {
        if (n_paths <= 0)
            throw std::invalid_argument("SimConfig: n_paths must be positive");
        if (n_steps <= 0)
            throw std::invalid_argument("SimConfig: n_steps must be positive");
        if (!finite(T) || T <= 0.0f)
            throw std::invalid_argument("SimConfig: T must be finite and positive");
        if (!finite(initial_spot) || initial_spot <= 0.0f)
            throw std::invalid_argument("SimConfig: initial_spot must be finite and positive");
        if (!finite(risk_free_rate))
            throw std::invalid_argument("SimConfig: risk_free_rate must be finite");
        if (n_threads < 0)
            throw std::invalid_argument("SimConfig: n_threads must not be negative");
        if (compaction_threshold < 0)
            throw std::invalid_argument("SimConfig: compaction_threshold must not be negative");
    }

    [[nodiscard]] float dt()              const { return T / static_cast<float>(n_steps); }
    [[nodiscard]] float discount_factor() const { return std::exp(-risk_free_rate * T); }
    [[nodiscard]] int   thread_count()    const {
        if (n_threads > 0) return n_threads;
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        return hw > 0 ? hw : 1;
    }
};

struct SimulationResult {
    double price            = 0.0;
    double std_error        = 0.0;
    int    paths_simulated  = 0;
    double lane_utilisation = 0.0;
    bool   truncated        = false;

    double welford_mean = 0.0;
    double welford_m2   = 0.0;
    double discount_factor = 1.0;
    std::int64_t live_lane_steps = 0;
    std::int64_t issued_lane_steps = 0;
};

/// merge two Welford partial results (Chan's parallel algorithm) > numerically stable combination of two independent Welford accumulators
inline SimulationResult welford_merge(const SimulationResult& a, const SimulationResult& b) {
    if (a.paths_simulated == 0) return b;
    if (b.paths_simulated == 0) return a;
    if (a.discount_factor != b.discount_factor)
        throw std::invalid_argument("cannot merge results with different discount factors");

    int    n_ab = a.paths_simulated + b.paths_simulated;
    double delta = b.welford_mean - a.welford_mean;
    double mean_ab = a.welford_mean + delta * b.paths_simulated / n_ab;
    double m2_ab = a.welford_m2 + b.welford_m2
                 + delta * delta * static_cast<double>(a.paths_simulated)
                   * static_cast<double>(b.paths_simulated) / n_ab;

    double variance = (n_ab > 1) ? m2_ab / (n_ab - 1) : 0.0;
    double std_err  = (n_ab > 1) ? std::sqrt(variance / n_ab) : 0.0;

    const std::int64_t live_steps = a.live_lane_steps + b.live_lane_steps;
    const std::int64_t issued_steps = a.issued_lane_steps + b.issued_lane_steps;
    double util = issued_steps > 0
        ? static_cast<double>(live_steps) / issued_steps : 0.0;

    return SimulationResult{
        .price            = mean_ab * a.discount_factor,
        .std_error        = std_err * a.discount_factor,
        .paths_simulated  = n_ab,
        .lane_utilisation = util,
        .truncated        = a.truncated || b.truncated,
        .welford_mean     = mean_ab,
        .welford_m2       = m2_ab,
        .discount_factor  = a.discount_factor,
        .live_lane_steps = live_steps,
        .issued_lane_steps = issued_steps
    };
}

} // namespace simd_mc
