#pragma once

#include "../models/gbm.hpp"
#include "../barriers/single_barrier.hpp"
#include "../payoffs/european.hpp"
#include "../rng/philox.hpp"
#include "../core/sim_config.hpp"
#include "../core/vector_moments.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace simd_mc {

/// Quotes in one batch share GBM parameters, initial spot, maturity, and
/// discrete monitoring dates. Bridge-monitored contracts are not eligible.
struct BatchQuote {
    barriers::Direction direction = barriers::Direction::Down;
    float barrier = 90.0f;
    payoffs::OptionType option = payoffs::OptionType::Call;
    float strike = 100.0f;
};

struct BatchResult {
    std::vector<SimulationResult> quotes;
    std::optional<SimulationResult> portfolio;
};

namespace batch_detail {

struct Statistics {
    int n = 0;
    double mean = 0;
    double m2 = 0;

    [[nodiscard]] SimulationResult result(float discount,
                                          std::int64_t live_lane_steps,
                                          std::int64_t issued_lane_steps) const {
        const double variance = n > 1 ? std::max(0.0, m2 / (n - 1)) : 0.0;
        return {.price = mean * discount,
                .std_error = n > 1 ? std::sqrt(variance / n) * discount : 0.0,
                .paths_simulated = n,
                .lane_utilisation = issued_lane_steps > 0
                    ? double(live_lane_steps) / issued_lane_steps : 0.0,
                .welford_mean = mean,
                .welford_m2 = m2,
                .discount_factor = discount,
                .live_lane_steps = live_lane_steps,
                .issued_lane_steps = issued_lane_steps};
    }
};

// Each lane accumulates independent path statistics in double precision.
struct VectorStatistics {
    using DoubleV = stdx::fixed_size_simd<double, FloatV::size()>;
    DoubleV mean{0.0};
    DoubleV m2{0.0};
    std::size_t blocks = 0;
    std::size_t tail = 0;

    void add(DoubleV value, std::size_t lanes) {
        ++blocks;
        tail = lanes == FloatV::size() ? 0 : lanes;
        const DoubleV indices([](auto i) { return double(i); });
        const auto valid = indices < DoubleV(double(lanes));
        simd_mc::detail::update_vector_moments(value, double(blocks), valid, mean, m2);
    }

    Statistics result() const {
        Statistics combined;
        for (std::size_t lane = 0; lane < FloatV::size(); ++lane) {
            const int count = static_cast<int>(blocks - (tail && lane >= tail ? 1 : 0));
            if (!count) continue;
            if (!combined.n) {
                combined = {count, mean[lane], m2[lane]};
                continue;
            }
            const double delta = mean[lane] - combined.mean;
            const int total = combined.n + count;
            combined.m2 += m2[lane] + delta * delta * combined.n * count / total;
            combined.mean += delta * count / total;
            combined.n = total;
        }
        return combined;
    }
};

inline BatchResult run_chunk(models::GBM model, std::span<const BatchQuote> quotes,
                             std::span<const double> weights, SimConfig config,
                             int n_paths, uint32_t seed) {
    const bool portfolio_requested = !weights.empty();
    std::vector<VectorStatistics> stats(quotes.size());
    VectorStatistics portfolio;
    using DoubleV = VectorStatistics::DoubleV;
    rng::Philox<FloatV> random(seed);
    model.set_timestep(config.dt());
    const FloatV initial(config.initial_spot);
    const int width = static_cast<int>(FloatV::size());
    bool has_down = false, has_up = false;
    float easiest_down = std::numeric_limits<float>::infinity();
    float easiest_up = -std::numeric_limits<float>::infinity();
    for (const auto& quote : quotes) {
        if (quote.direction == barriers::Direction::Down) {
            has_down = true;
            easiest_down = std::min(easiest_down, quote.barrier);
        } else {
            has_up = true;
            easiest_up = std::max(easiest_up, quote.barrier);
        }
    }
    std::int64_t live_lane_steps = 0;
    std::int64_t issued_steps = 0;

    for (std::int64_t block = 0; block < n_paths; block += width) {
        FloatV spot = initial;
        FloatV low = initial;
        FloatV high = initial;
        auto valid = typename FloatV::mask_type(false);
        for (int lane = 0; lane < std::min<std::int64_t>(width, n_paths - block); ++lane)
            valid[lane] = true;
        auto active = typename FloatV::mask_type(false);
        if (has_down) active = initial > FloatV(easiest_down);
        if (has_up) active = active || (initial < FloatV(easiest_up));
        active = active && valid;
        IntV block_live_counts(0);
        for (int step = 0; step < config.n_steps; ++step) {
            if ((step & 7) == 0 && none_of(active)) break;
            stdx::where(float_mask_to_int(active), block_live_counts) += IntV(1);
            ++issued_steps;
            spot = model.evolve(spot, random.next_normal(), config.dt());
            if (has_down) low = stdx::min(low, spot);
            if (has_up) high = stdx::max(high, spot);
            active = typename FloatV::mask_type(false);
            if (has_down) active = low > FloatV(easiest_down);
            if (has_up) active = active || (high < FloatV(easiest_up));
            active = active && valid;
        }
        live_lane_steps += stdx::reduce(block_live_counts);
        const auto lanes = static_cast<std::size_t>(std::min<std::int64_t>(width, n_paths - block));
        DoubleV portfolio_payoff(0.0);
        for (std::size_t q = 0; q < quotes.size(); ++q) {
            const auto& quote = quotes[q];
            const auto survived = quote.direction == barriers::Direction::Down
                ? low > FloatV(quote.barrier) : high < FloatV(quote.barrier);
            const FloatV intrinsic = quote.option == payoffs::OptionType::Call
                ? spot - FloatV(quote.strike) : FloatV(quote.strike) - spot;
            const FloatV payoff = select(survived, stdx::max(intrinsic, FloatV(0.0f)), FloatV(0.0f));
            const DoubleV value = stdx::static_simd_cast<DoubleV>(payoff);
            stats[q].add(value, lanes);
            if (portfolio_requested) portfolio_payoff += DoubleV(weights[q]) * value;
        }
        if (portfolio_requested) portfolio.add(portfolio_payoff, lanes);
    }

    const std::int64_t issued_lane_steps = issued_steps * width;
    BatchResult result;
    result.quotes.reserve(quotes.size());
    for (const auto& item : stats)
        result.quotes.push_back(item.result().result(config.discount_factor(),
                                            live_lane_steps, issued_lane_steps));
    if (portfolio_requested)
        result.portfolio = portfolio.result().result(config.discount_factor(),
                                            live_lane_steps, issued_lane_steps);
    return result;
}

} // namespace batch_detail

/// Evaluate compatible discrete barrier calls/puts on shared SIMD paths.
/// Optional portfolio weights produce a pathwise portfolio standard error,
/// which includes covariance from using common random paths.
inline BatchResult price_batch(models::GBM model, std::span<const BatchQuote> quotes,
                               SimConfig config, std::span<const double> weights = {}) {
    if (!weights.empty() && weights.size() != quotes.size())
        throw std::invalid_argument("portfolio weights must match quote count");
    BatchResult empty;
    empty.quotes.resize(quotes.size());
    if (quotes.empty() || config.n_paths <= 0 || config.n_steps <= 0) return empty;

    int threads = 1;
#ifdef _OPENMP
    threads = std::min(config.thread_count(), omp_get_max_threads());
    if (config.n_threads == 0 && config.n_paths < 8192) threads = 1;
#endif
    threads = std::max(1, std::min(threads, config.n_paths));
    const int chunks = std::max(1, std::min(threads * 4,
        1 + (config.n_paths - 1) / 4096));
    const int base = config.n_paths / chunks;
    const int remainder = config.n_paths % chunks;
    std::vector<BatchResult> partial(chunks);

#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
#endif
    for (int chunk = 0; chunk < chunks; ++chunk) {
        partial[chunk] = batch_detail::run_chunk(model, quotes, weights, config,
            base + (chunk < remainder),
            static_cast<uint32_t>(42u + static_cast<uint32_t>(chunk) * 1000003u));
    }

    BatchResult merged;
    merged.quotes.resize(quotes.size());
    for (const auto& p : partial) {
        for (std::size_t q = 0; q < quotes.size(); ++q)
            merged.quotes[q] = welford_merge(merged.quotes[q], p.quotes[q]);
        if (p.portfolio)
            merged.portfolio = merged.portfolio
                ? welford_merge(*merged.portfolio, *p.portfolio) : *p.portfolio;
    }
    return merged;
}

} // namespace simd_mc
