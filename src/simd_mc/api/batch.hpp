#pragma once

#include "../models/gbm.hpp"
#include "../barriers/single_barrier.hpp"
#include "../payoffs/european.hpp"
#include "../rng/sobol.hpp"
#include "../core/block_termination.hpp"
#include "../core/sim_config.hpp"
#include "../core/vector_moments.hpp"
#include "batch_compaction.hpp"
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
/// discrete monitoring dates. The batch engines evolve GBM log returns and
/// convert to spot at payoff. Bridge-monitored contracts are not eligible.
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

// Unlike fixed blocks, completion masks can differ on every iteration.
struct CompactStatistics {
    using DoubleV = VectorStatistics::DoubleV;
    DoubleV mean{0.0}, m2{0.0};
    void add(DoubleV value, typename DoubleV::mask_type mask, DoubleV inverse_count) {
        const DoubleV delta = value - mean;
        const DoubleV next = mean + delta * inverse_count;
        stdx::where(mask, m2) = m2 + delta * (value - next);
        stdx::where(mask, mean) = next;
    }
    Statistics result(DoubleV count, int total_paths) const {
        Statistics combined;
        for (std::size_t i = 0; i < FloatV::size(); ++i) {
            const int n = static_cast<int>(count[i]);
            if (!n) continue;
            if (!combined.n) { combined = {n, mean[i], m2[i]}; continue; }
            const double delta = mean[i] - combined.mean;
            const int total = combined.n + n;
            combined.m2 += m2[i] + delta * delta * combined.n * n / total;
            combined.mean += delta * n / total;
            combined.n = total;
        }
        const int zeros = total_paths - combined.n;
        if (zeros && combined.n) {
            combined.m2 += combined.mean * combined.mean * combined.n * zeros / total_paths;
            combined.mean *= double(combined.n) / total_paths;
        }
        combined.n = total_paths;
        return combined;
    }
};

// Paths and barriers are measured as log returns relative to the initial spot.
struct LogBarriers {
    std::vector<float> levels;
    bool has_down = false;
    bool has_up = false;
    float down = std::numeric_limits<float>::infinity();
    float up = -std::numeric_limits<float>::infinity();

    LogBarriers(std::span<const BatchQuote> quotes, double initial_spot) {
        levels.reserve(quotes.size());
        for (const auto& quote : quotes) {
            const double level = quote.barrier;
            const double ratio = level / initial_spot;
            // GBM spot is positive. A zero down barrier is useful for vanilla batches.
            const float log_level = level <= 0.0 ? -std::numeric_limits<float>::infinity()
                : static_cast<float>(ratio >= 0.5 && ratio <= 2.0
                    ? std::log1p((level - initial_spot) / initial_spot) : std::log(ratio));
            levels.push_back(log_level);
            if (quote.direction == barriers::Direction::Down) {
                has_down = true;
                down = std::min(down, log_level);
            } else {
                has_up = true;
                up = std::max(up, log_level);
            }
        }
    }
};

inline FloatV log_increment(FloatV drift, FloatV diffusion, FloatV normal) {
#ifdef __FMA__
    // Round each increment before adding it to the path, even under fast-math.
    return stdx::fma(diffusion, normal, drift);
#elif __has_builtin(__builtin_assoc_barrier)
    // GCC's reassociation barrier takes a compiler vector type.
    using Native = float __attribute__((vector_size(sizeof(FloatV))));
    const auto increment = __builtin_bit_cast(Native, drift + diffusion * normal);
    return __builtin_bit_cast(FloatV, __builtin_assoc_barrier(increment));
#else
    return drift + diffusion * normal;
#endif
}

inline FloatV terminal_spots(FloatV log_spot, MaskV mature, float initial_spot) {
    FloatV spot = FloatV(initial_spot) * simd_exp(log_spot);
    // The return factor can exceed the SIMD exp range even when spot is representable.
    const auto wide = mature && ((log_spot < FloatV(-87.0f)) || (log_spot > FloatV(88.0f)));
    if (any_of(wide)) {
        for (std::size_t lane = 0; lane < FloatV::size(); ++lane)
            if (wide[lane])
                spot[lane] = static_cast<float>(double(initial_spot) * std::exp(double(log_spot[lane])));
    }
    return spot;
}

inline BatchResult run_compact_chunk(models::GBM model, std::span<const BatchQuote> quotes,
                                     const LogBarriers& log_barriers,
                                     std::span<const double> weights, SimConfig config,
                                     int n_paths, uint32_t seed) {
    using DoubleV = CompactStatistics::DoubleV;
    std::vector<CompactStatistics> stats(quotes.size());
    CompactStatistics portfolio;
    DoubleV counts(0.0);
    rng::Sobol<FloatV> random(seed);
    const FloatV drift(model.drift_per_step), diffusion(model.vol_sqrt_dt);
    const int threshold = std::clamp(config.compaction_threshold > 0
        ? config.compaction_threshold : (config.n_steps >= 128 ? 1 : 2),
        1, static_cast<int>(FloatV::size()));
    if ((!log_barriers.has_down || 0.0f <= log_barriers.down) &&
        (!log_barriers.has_up || 0.0f >= log_barriers.up)) {
        BatchResult result;
        result.quotes.resize(quotes.size());
        for (auto& quote : result.quotes)
            quote = Statistics{n_paths, 0.0, 0.0}.result(config.discount_factor(), 0, 0);
        if (!weights.empty()) result.portfolio = Statistics{n_paths, 0.0, 0.0}.result(config.discount_factor(), 0, 0);
        return result;
    }
    MaskV needs_refill(true);
    IntV steps_remaining(0);
    FloatV log_spot(0.0f), low(0.0f), high(0.0f);
    int started = 0;
    std::int64_t live_steps = 0, issued_steps = 0;
    while (started < n_paths || any_of(!needs_refill)) {
        const int available = popcount(needs_refill);
        if (available && started < n_paths) {
            auto refill = needs_refill;
            const int admitted = std::min(available, n_paths - started);
            if (admitted < available) {
                int remaining = admitted;
                for (std::size_t i = 0; i < FloatV::size(); ++i) {
                    if (refill[i]) { refill[i] = remaining > 0; if (remaining) --remaining; }
                }
            }
            started += admitted;
            stdx::where(refill, log_spot) = FloatV(0.0f);
            stdx::where(refill, low) = FloatV(0.0f);
            stdx::where(refill, high) = FloatV(0.0f);
            stdx::where(float_mask_to_int(refill), steps_remaining) = IntV(config.n_steps);
            needs_refill = needs_refill && !refill;
        }
        const auto alive = !needs_refill;
        auto completed = FloatV::mask_type(false);
        if (any_of(alive)) {
            live_steps += popcount(alive);
            issued_steps += FloatV::size();
            log_spot += log_increment(drift, diffusion, random.next_normal());
            if (log_barriers.has_down) low = stdx::min(low, log_spot);
            if (log_barriers.has_up) high = stdx::max(high, log_spot);
            stdx::where(float_mask_to_int(alive), steps_remaining) -= IntV(1);
            auto still_alive = FloatV::mask_type(false);
            if (log_barriers.has_down) still_alive = low > FloatV(log_barriers.down);
            if (log_barriers.has_up) still_alive = still_alive || (high < FloatV(log_barriers.up));
            completed = alive && (!still_alive || int_mask_to_float(steps_remaining == IntV(0)));
        }
        if (any_of(completed)) {
            const auto maturity = completed && int_mask_to_float(steps_remaining == IntV(0));
            if (any_of(maturity)) {
                const FloatV spot = terminal_spots(log_spot, maturity, config.initial_spot);
                FloatV mask_values(0.0f);
                stdx::where(maturity, mask_values) = FloatV(1.0f);
                const auto mask = stdx::static_simd_cast<DoubleV>(mask_values) != DoubleV(0.0);
                stdx::where(mask, counts) += DoubleV(1.0);
                const DoubleV inverse_count = DoubleV(1.0) / stdx::max(counts, DoubleV(1.0));
                DoubleV portfolio_value(0.0);
                for (std::size_t q = 0; q < quotes.size(); ++q) {
                    const auto& quote = quotes[q];
                    const auto survived = quote.direction == barriers::Direction::Down
                        ? low > FloatV(log_barriers.levels[q]) : high < FloatV(log_barriers.levels[q]);
                    const FloatV intrinsic = quote.option == payoffs::OptionType::Call
                        ? spot - FloatV(quote.strike) : FloatV(quote.strike) - spot;
                    const FloatV payoff = select(survived, stdx::max(intrinsic, FloatV(0.0f)), FloatV(0.0f));
                    const DoubleV value = stdx::static_simd_cast<DoubleV>(payoff);
                    stats[q].add(value, mask, inverse_count);
                    if (!weights.empty()) portfolio_value += DoubleV(weights[q]) * value;
                }
                if (!weights.empty()) portfolio.add(portfolio_value, mask, inverse_count);
            }
            needs_refill = needs_refill || completed;
            const int vacant = popcount(needs_refill);
            if (started < n_paths && vacant >= threshold && vacant < int(FloatV::size())) {
                compact_state(!needs_refill, log_spot, low, high, steps_remaining);
                const FloatV positions([](auto i) { return float(i); });
                needs_refill = positions >= FloatV(float(FloatV::size() - vacant));
            }
        }
    }
    BatchResult result;
    result.quotes.reserve(quotes.size());
    for (const auto& item : stats)
        result.quotes.push_back(item.result(counts, n_paths).result(config.discount_factor(), live_steps, issued_steps));
    if (!weights.empty()) result.portfolio = portfolio.result(counts, n_paths).result(config.discount_factor(), live_steps, issued_steps);
    return result;
}

template<bool Paired = false>
inline BatchResult run_chunk(models::GBM model, std::span<const BatchQuote> quotes,
                             const LogBarriers& log_barriers,
                             std::span<const double> weights, SimConfig config,
                             int n_paths, uint32_t seed) {
    const bool portfolio_requested = !weights.empty();
    std::vector<VectorStatistics> stats(quotes.size());
    VectorStatistics portfolio;
    using DoubleV = VectorStatistics::DoubleV;
    rng::Sobol<FloatV> random(seed);
    const FloatV drift(model.drift_per_step), diffusion(model.vol_sqrt_dt);
    const FloatV initial(0.0f);
    const int width = static_cast<int>(FloatV::size());
    std::int64_t live_lane_steps = 0;
    std::int64_t issued_steps = 0;

    for (std::int64_t block = 0; block < n_paths; block += width) {
        FloatV log_spot = initial;
        FloatV low = initial;
        FloatV high = initial;
        auto valid = typename FloatV::mask_type(false);
        for (int lane = 0; lane < std::min<std::int64_t>(width, n_paths - block); ++lane)
            valid[lane] = true;
        auto active = typename FloatV::mask_type(false);
        if (log_barriers.has_down) active = initial > FloatV(log_barriers.down);
        if (log_barriers.has_up) active = active || (initial < FloatV(log_barriers.up));
        active = active && valid;
        IntV block_live_counts(0);
        const auto advance = [&](FloatV z) {
            stdx::where(float_mask_to_int(active), block_live_counts) += IntV(1);
            ++issued_steps;
            log_spot += log_increment(drift, diffusion, z);
            if (log_barriers.has_down) low = stdx::min(low, log_spot);
            if (log_barriers.has_up) high = stdx::max(high, log_spot);
            active = typename FloatV::mask_type(false);
            if (log_barriers.has_down) active = low > FloatV(log_barriers.down);
            if (log_barriers.has_up) active = active || (high < FloatV(log_barriers.up));
            active = active && valid;
        };
        for (std::int64_t step = 0; step < config.n_steps; step += Paired ? 2 : 1) {
            if ((step & 7) == 0 && BlockTermination<MaskV>::finished_active(active)) break;
            if constexpr (Paired) {
                // Each lane keeps its path for both dates. Check barriers after each update.
                const auto [z0, z1] = random.next_normal_pair();
                advance(z0);
                if (step + 1 < config.n_steps) advance(z1);
            } else {
                advance(random.next_normal());
            }
        }
        live_lane_steps += stdx::reduce(block_live_counts);
        const auto lanes = static_cast<std::size_t>(std::min<std::int64_t>(width, n_paths - block));
        const FloatV spot = any_of(active) ? terminal_spots(log_spot, active, config.initial_spot) : initial;
        DoubleV portfolio_payoff(0.0);
        for (std::size_t q = 0; q < quotes.size(); ++q) {
            const auto& quote = quotes[q];
            const auto survived = quote.direction == barriers::Direction::Down
                ? low > FloatV(log_barriers.levels[q]) : high < FloatV(log_barriers.levels[q]);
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
namespace batch_detail {
template<bool Paired = false>
inline BatchResult price_batch_impl(models::GBM model, std::span<const BatchQuote> quotes,
                                    SimConfig config, std::span<const double> weights, bool compact) {
    config.validate();
#if defined(__AVX512F__)
    constexpr bool supported = FloatV::size() == 4 || FloatV::size() == 8 || FloatV::size() == 16;
#elif defined(__AVX2__)
    constexpr bool supported = FloatV::size() == 4 || FloatV::size() == 8;
#elif defined(__SSE2__)
    constexpr bool supported = FloatV::size() == 4;
#else
    constexpr bool supported = false;
#endif
    if (compact && !supported)
        throw std::runtime_error("compact batch requires SSE2, AVX2, or AVX512 SIMD");
    if (!weights.empty() && weights.size() != quotes.size())
        throw std::invalid_argument("portfolio weights must match quote count");
    // Bit-cast finiteness checks: std::isfinite can be optimised away
    // under -ffast-math. A NaN barrier would otherwise price as a vanilla
    // (log-level NaN, comparisons false), a NaN strike as 0, and a NaN
    // weight would poison the portfolio. Deliberate edge values stay
    // legal: barrier <= 0 (down) is a vanilla sheet, strike 0, and
    // already-dead quotes price 0.
    for (const auto& quote : quotes) {
        if (!SimConfig::finite(quote.barrier))
            throw std::invalid_argument("BatchQuote barrier must be finite");
        if (!SimConfig::finite(quote.strike))
            throw std::invalid_argument("BatchQuote strike must be finite");
    }
    for (const double weight : weights) {
        if ((std::bit_cast<std::uint64_t>(weight) & 0x7ff0000000000000ull)
                == 0x7ff0000000000000ull)
            throw std::invalid_argument("portfolio weights must be finite");
    }
    BatchResult empty;
    empty.quotes.resize(quotes.size());
    if (quotes.empty()) return empty;
    const LogBarriers log_barriers(quotes, config.initial_spot);
    model.set_timestep(config.dt());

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
        partial[chunk] = (compact ? batch_detail::run_compact_chunk : batch_detail::run_chunk<Paired>)(model, quotes, log_barriers, weights, config,
            base + (chunk < remainder),
            static_cast<uint32_t>(config.seed + static_cast<uint32_t>(chunk) * 1000003u));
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

} // namespace batch_detail

inline BatchResult price_batch(models::GBM model, std::span<const BatchQuote> quotes,
                               SimConfig config, std::span<const double> weights = {}) {
    return batch_detail::price_batch_impl(model, quotes, config, weights, false);
}

/// Fixed blocks with two successive shocks per Box–Muller pair.
/// Uses a different seeded stream from price_batch for multi-step paths.
inline BatchResult price_batch_paired(models::GBM model, std::span<const BatchQuote> quotes,
                                      SimConfig config, std::span<const double> weights = {}) {
    // A single observation has no second use for the paired transform.
    if (config.n_steps == 1) return price_batch(model, quotes, config, weights);
    return batch_detail::price_batch_impl<true>(model, quotes, config, weights, false);
}

inline BatchResult price_batch_compact(models::GBM model, std::span<const BatchQuote> quotes,
                                       SimConfig config, std::span<const double> weights = {}) {
    return batch_detail::price_batch_impl(model, quotes, config, weights, true);
}

} // namespace simd_mc
