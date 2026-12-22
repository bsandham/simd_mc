#pragma once
/// Knock-in via vanilla minus zero-rebate knock-out parity.
#include "builder.hpp"
#include "../barriers/double_knock_out.hpp"
#include <cmath>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <type_traits>

namespace simd_mc {

// Explicit opt-in: eligible policies must knock out exactly on the event that
// activates the corresponding knock-in and must have zero rebate.
template <typename Barrier> struct knock_in_barrier_eligible : std::false_type {};
template <barriers::Direction Dir, bool Bridge>
struct knock_in_barrier_eligible<barriers::SingleBarrier<Dir, Bridge>> : std::true_type {};
template <>
struct knock_in_barrier_eligible<barriers::DoubleKnockOut> : std::true_type {};

namespace detail {
inline bool knock_in_finite(float x) {
    return (std::bit_cast<std::uint32_t>(x) & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}
inline bool knock_in_finite(double x) {
    return (std::bit_cast<std::uint64_t>(x) & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}
template <typename Barrier>
void validate_knock_in_barrier(const Barrier&, models::GBM) {}
template <barriers::Direction Dir, bool Bridge>
void validate_knock_in_barrier(const barriers::SingleBarrier<Dir, Bridge>& barrier, models::GBM model) {
    if (!knock_in_finite(barrier.level) || barrier.level <= 0)
        throw std::invalid_argument("knock-in: invalid barrier level");
    if constexpr (Bridge) {
        if (!knock_in_finite(barrier.vol) || barrier.vol != model.volatility)
            throw std::invalid_argument("knock-in: bridge and model volatilities must match");
    }
}
template <typename Barrier>
void validate_knock_in_step(models::GBM model, const Barrier&, SimConfig cfg) {
    const float dt = cfg.dt();
    if (!knock_in_finite(dt) || dt < std::numeric_limits<float>::min())
        throw std::invalid_argument("knock-in: timestep outside float range");
    model.set_timestep(dt);
    if (!knock_in_finite(model.drift_per_step) ||
        !knock_in_finite(model.vol_sqrt_dt) ||
        (model.volatility > 0 && model.vol_sqrt_dt < std::numeric_limits<float>::min()))
        throw std::invalid_argument("knock-in: GBM step outside float range");
}
template <barriers::Direction Dir, bool Bridge>
void validate_knock_in_step(models::GBM model, const barriers::SingleBarrier<Dir, Bridge>& barrier, SimConfig cfg) {
    validate_knock_in_step<barriers::SingleBarrier<Dir, Bridge>>(model, barrier, cfg);
    if constexpr (Bridge) {
        if (model.volatility > 0) {
            const float variance = barrier.vol * barrier.vol * cfg.dt();
            if (!knock_in_finite(variance) || variance < std::numeric_limits<float>::min())
                throw std::invalid_argument("knock-in: bridge variance outside float range");
        }
    }
}
inline double knock_in_normal_cdf(double x) {
    return .5 * std::erfc(-x / std::sqrt(2.));
}

template <payoffs::OptionType Type>
double knock_in_vanilla(models::GBM model, payoffs::European<Type> payoff, SimConfig cfg) {
    const double s = cfg.initial_spot, k = payoff.strike, t = cfg.T;
    const double growth = static_cast<double>(model.risk_free_rate) - model.dividend_yield;
    const double sigma = model.volatility;
    const double discount = cfg.discount_factor();
    const double forward = s * std::exp(growth * t);
    if (t == 0 || sigma == 0 || k == 0) {
        if constexpr (Type == payoffs::OptionType::Call)
            return discount * std::max(forward - k, 0.0);
        else return discount * std::max(k - forward, 0.0);
    }
    const double stdev = sigma * std::sqrt(t);
    const double d1 = (std::log(s / k) + (growth + .5 * sigma * sigma) * t) / stdev;
    const double d2 = d1 - stdev;
    if constexpr (Type == payoffs::OptionType::Call)
        return discount * (forward * knock_in_normal_cdf(d1) - k * knock_in_normal_cdf(d2));
    else return discount * (k * knock_in_normal_cdf(-d2) - forward * knock_in_normal_cdf(-d1));
}

template <typename Barrier, typename Payoff>
SimulationResult knock_in_ko(models::GBM model, Barrier barrier, Payoff payoff, SimConfig cfg) {
    return price(model, barrier, payoff, cfg);
}
template <barriers::Direction Dir, bool Bridge, typename Payoff>
SimulationResult knock_in_ko(models::GBM model, barriers::SingleBarrier<Dir, Bridge> barrier,
                              Payoff payoff, SimConfig cfg) {
    if constexpr (Bridge) {
        if (model.volatility == 0)
            return price(model, barriers::SingleBarrier<Dir, false>{.level = barrier.level}, payoff, cfg);
    }
    return price(model, barrier, payoff, cfg);
}
} // namespace detail

/// The returned standard error is that of the KO estimator. The analytic
/// vanilla is exact for continuous GBM; the KO engine evolves float-valued GBM,
/// so parity also inherits its floating-point discretization error. Negative
/// estimates are possible from Monte Carlo noise and are not clipped.
/// GBM's rate determines drift; SimConfig's rate determines discounting.
template <typename Barrier, payoffs::OptionType Type>
    requires knock_in_barrier_eligible<Barrier>::value
SimulationResult price_knock_in(models::GBM model, Barrier barrier,
                                payoffs::European<Type> payoff, SimConfig config) {
    // Match price()/price_batch(): a bad config throws rather than silently
    // pricing nothing. Checked before the initially-dead and T == 0
    // shortcuts below, which are supported cases but not a licence to skip
    // validation. (config.validate() itself cannot be used: it rejects
    // T == 0, which knock-in supports as an expired contract.)
    if (config.n_paths <= 0)
        throw std::invalid_argument("knock-in: n_paths must be positive");
    if (config.n_steps <= 0)
        throw std::invalid_argument("knock-in: n_steps must be positive");
    if (config.n_threads < 0)
        throw std::invalid_argument("knock-in: n_threads must not be negative");
    if (config.compaction_threshold < 0)
        throw std::invalid_argument("knock-in: compaction_threshold must not be negative");
    if (!detail::knock_in_finite(config.initial_spot) ||
        !detail::knock_in_finite(payoff.strike) ||
        !detail::knock_in_finite(model.risk_free_rate) ||
        !detail::knock_in_finite(model.dividend_yield) ||
        !detail::knock_in_finite(model.volatility) ||
        !detail::knock_in_finite(config.T) ||
        !detail::knock_in_finite(config.risk_free_rate) ||
        !(config.initial_spot > 0) || !(payoff.strike >= 0) ||
        !(model.volatility >= 0) || !(config.T >= 0))
        throw std::invalid_argument("knock-in: invalid spot, strike, volatility or maturity");
    // Fast-math can flush a positive subnormal maturity to zero before dt
    // is formed; inspect its representation before the zero-time shortcut.
    const auto time_bits = std::bit_cast<std::uint32_t>(config.T) & UINT32_C(0x7fffffff);
    if (time_bits != 0 && time_bits < UINT32_C(0x00800000))
        throw std::invalid_argument("knock-in: maturity outside float range");
    detail::validate_knock_in_barrier(barrier, model);
    const double discount = config.discount_factor();
    if (!detail::knock_in_finite(discount) || discount <= 0)
        throw std::invalid_argument("knock-in: unusable discount factor");
    const double vanilla = detail::knock_in_vanilla(model, payoff, config);
    if (!detail::knock_in_finite(vanilla) || !detail::knock_in_finite(vanilla / discount))
        throw std::invalid_argument("knock-in: vanilla value is not finite");
    if (!barrier.initially_alive(config.initial_spot))
        return {.price = vanilla, .paths_simulated = config.n_paths,
                .welford_mean = vanilla / discount, .discount_factor = discount};
    if (config.T == 0)
        return {.paths_simulated = config.n_paths, .discount_factor = discount};
    detail::validate_knock_in_step(model, barrier, config);
    auto result = detail::knock_in_ko(model, barrier, payoff, config);
    if (!detail::knock_in_finite(result.price) || !detail::knock_in_finite(result.std_error) ||
        !detail::knock_in_finite(result.welford_mean) || !detail::knock_in_finite(result.welford_m2))
        throw std::overflow_error("knock-in: KO result outside float range");
    result.price = vanilla - result.price;
    result.welford_mean = vanilla / discount - result.welford_mean;
    return result;
}
} // namespace simd_mc
