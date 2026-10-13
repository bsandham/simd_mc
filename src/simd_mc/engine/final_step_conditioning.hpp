#pragma once

#include "../models/gbm.hpp"
#include "../barriers/single_barrier.hpp"
#include "../payoffs/european.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace simd_mc::detail {

inline double normal_cdf_difference(double lo, double hi) {
    constexpr double inv_sqrt_two = 0.70710678118654752440;
    if (hi <= lo) return 0.0;
    if (lo > 0.0)
        return 0.5 * (std::erfc(lo * inv_sqrt_two)
                    - std::erfc(hi * inv_sqrt_two));
    return 0.5 * (std::erfc(-hi * inv_sqrt_two)
                - std::erfc(-lo * inv_sqrt_two));
}

template <barriers::Direction Dir, payoffs::OptionType Type>
double conditional_final_payoff(
    float spot, const models::GBM& model,
    const barriers::SingleBarrier<Dir, false>& barrier,
    const payoffs::European<Type>& payoff, float dt) {
    const double lower_barrier = Dir == barriers::Direction::Down
        ? double(barrier.level) : 0.0;
    const double upper_barrier = Dir == barriers::Direction::Up
        ? double(barrier.level) : std::numeric_limits<double>::infinity();
    const double lower = Type == payoffs::OptionType::Call
        ? std::max(lower_barrier, double(payoff.strike)) : lower_barrier;
    const double upper = Type == payoffs::OptionType::Put
        ? std::min(upper_barrier, double(payoff.strike)) : upper_barrier;
    if (upper <= lower || spot <= 0.0f) return 0.0;

    const double sigma = model.volatility;
    const double drift = double(model.risk_free_rate) - double(model.dividend_yield)
                       - 0.5 * sigma * sigma;
    const double log_mean = std::log(double(spot)) + drift * double(dt);
    if (sigma == 0.0 || dt <= 0.0f) {
        const double terminal = std::exp(log_mean);
        if (terminal <= lower || terminal >= upper) return 0.0;
        return Type == payoffs::OptionType::Call
            ? std::max(terminal - double(payoff.strike), 0.0)
            : std::max(double(payoff.strike) - terminal, 0.0);
    }
    const double variance = sigma * sigma * double(dt);
    const double sd = std::sqrt(variance);
    const double log_lo = lower > 0.0 ? std::log(lower)
        : -std::numeric_limits<double>::infinity();
    const double log_hi = std::isfinite(upper) ? std::log(upper)
        : std::numeric_limits<double>::infinity();
    const double probability = normal_cdf_difference(
        (log_lo - log_mean) / sd, (log_hi - log_mean) / sd);
    const double first_moment = std::exp(log_mean + 0.5 * variance)
        * normal_cdf_difference((log_lo - log_mean - variance) / sd,
                                (log_hi - log_mean - variance) / sd);
    const double value = Type == payoffs::OptionType::Call
        ? first_moment - double(payoff.strike) * probability
        : double(payoff.strike) * probability - first_moment;
    return std::max(value, 0.0);
}

} // namespace simd_mc::detail
