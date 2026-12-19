#pragma once
/// simd_mc/analytic/barrier.hpp
/// Closed-form barrier prices for the cases where Monte Carlo is not needed.
///
/// The Monte Carlo engine prices discrete monitoring exactly but pays for it.
/// When the discreteness correction is small enough for the problem at hand the
/// closed form below costs a handful of normal CDFs instead, and
/// down_and_out_call_bgk() folds the correction into the barrier itself, the way
/// Broadie, Glasserman and Kou (1997) prescribe.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace simd_mc::analytic {

/// One European barrier contract. Field names match models::GBM and SimConfig so
/// a configuration can be read straight across.
struct BarrierOption {
    double spot       = 100.0;
    double strike     = 100.0;
    double barrier    = 90.0;
    double rate       = 0.05;
    double dividend   = 0.0;
    double volatility = 0.20;
    double maturity   = 1.0;
};

namespace detail {

inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

inline bool finite_barrier(double x) {
    // std::isfinite can be optimised away under the library's -ffast-math
    // flags; the exponent bits cannot. Local to this header (rather than
    // reusing black_scholes.hpp's detail::finite) so it stays standalone.
    return (std::bit_cast<std::uint64_t>(x) & 0x7ff0000000000000ull) !=
           0x7ff0000000000000ull;
}

inline void validate(const BarrierOption& o) {
    for (double x : {o.spot, o.strike, o.barrier, o.rate, o.dividend, o.volatility, o.maturity})
        if (!finite_barrier(x)) throw std::invalid_argument("analytic: nonfinite contract input");
    if (!(o.spot > 0 && o.strike > 0 && o.barrier > 0))
        throw std::invalid_argument("analytic: spot, strike and barrier must be positive");
    if (!(o.volatility > 0) || !(o.maturity > 0))
        throw std::invalid_argument("analytic: volatility and maturity must be positive");
}

} // namespace detail

/// Down-and-out call with continuous monitoring and no rebate.
///
/// With x = log(S/H) under geometric Brownian motion, the price is the integral
/// of the terminal payoff over the paths whose running minimum stayed positive.
/// The reflection principle turns that into a difference of two unrestricted
/// Gaussian integrals, one starting from x and one from -x, which is why there
/// is no special case for a barrier above the strike: the truncation at the
/// barrier lives in the lower integration limit.
inline double down_and_out_call(const BarrierOption& o) {
    detail::validate(o);
    if (o.barrier >= o.spot) return 0.0;             // knocked out at inception

    const double variance = o.volatility * o.volatility;
    const double sd       = o.volatility * std::sqrt(o.maturity);
    const double drift    = o.rate - o.dividend - 0.5 * variance;
    const double a        = std::log(o.spot / o.barrier);      // distance in log space
    const double lower    = std::max(0.0, std::log(o.strike / o.barrier));
    const double convex   = 0.5 * variance * o.maturity;

    // one unrestricted Gaussian integral: H*E[e^z 1{z>=lower}] - K*P(z >= lower)
    const auto integral = [&](double start, double weight) {
        const double mean = start + o.maturity * drift;
        return weight * (o.barrier * std::exp(mean + convex) *
                             detail::norm_cdf((mean + variance * o.maturity - lower) / sd)
                         - o.strike * detail::norm_cdf((mean - lower) / sd));
    };

    const double reflected = std::exp(-2.0 * drift * a / variance);
    const double price = std::exp(-o.rate * o.maturity)
                       * (integral(a, 1.0) - integral(-a, reflected));
    return price > 0.0 ? price : 0.0;
}

/// Up-and-out call with continuous monitoring and no rebate.
///
/// The mirror image of down_and_out_call(): with z = log(S_T/H), survival
/// needs z <= 0 and the payoff needs z >= log(K/H), so the Gaussian integrals
/// run over that interval instead of a half-line, the start sits at
/// -a = -log(H/S), and the reflected term carries exp(+2*drift*a/variance).
/// A strike at or above the barrier can never pay: surviving paths end
/// below H <= K.
inline double up_and_out_call(const BarrierOption& o) {
    detail::validate(o);
    if (o.barrier <= o.spot) return 0.0;             // knocked out at inception
    if (o.strike >= o.barrier) return 0.0;           // payoff unreachable alive

    const double variance = o.volatility * o.volatility;
    const double sd       = o.volatility * std::sqrt(o.maturity);
    const double drift    = o.rate - o.dividend - 0.5 * variance;
    const double a        = std::log(o.barrier / o.spot);      // distance in log space
    const double lower    = std::log(o.strike / o.barrier);    // negative, since K < H
    const double convex   = 0.5 * variance * o.maturity;

    // one unrestricted Gaussian integral: H*E[e^z 1{lower<=z<=0}] - K*P(lower<=z<=0)
    const auto integral = [&](double start, double weight) {
        const double mean = start + o.maturity * drift;
        return weight * (o.barrier * std::exp(mean + convex) *
                             (detail::norm_cdf((-mean - variance * o.maturity) / sd)
                              - detail::norm_cdf((lower - mean - variance * o.maturity) / sd))
                         - o.strike * (detail::norm_cdf(-mean / sd)
                                       - detail::norm_cdf((lower - mean) / sd)));
    };

    const double reflected = std::exp(2.0 * drift * a / variance);
    const double price = std::exp(-o.rate * o.maturity)
                       * (integral(-a, 1.0) - integral(a, reflected));
    return price > 0.0 ? price : 0.0;
}

/// The barrier that makes continuous monitoring mimic monitoring on `steps`
/// equally spaced dates: H is moved by exp(-/+ beta*sigma*sqrt(T/steps)) with
/// beta = -zeta(1/2)/sqrt(2*pi). Use `up` for an up-and-out barrier.
inline double bgk_shifted_barrier(double barrier, double volatility, double maturity,
                                  int steps, bool up) {
    constexpr double beta = 0.5825971579390106;
    if (steps < 1) throw std::invalid_argument("analytic: steps must be at least 1");
    if (!detail::finite_barrier(barrier) || !detail::finite_barrier(volatility) ||
        !detail::finite_barrier(maturity) ||
        !(barrier > 0) || !(volatility > 0) || !(maturity >= 0))
        throw std::invalid_argument("analytic: invalid barrier shift input");
    const double delta = beta * volatility * std::sqrt(maturity / static_cast<double>(steps));
    return up ? barrier * std::exp(delta) : barrier * std::exp(-delta);
}

/// Down-and-out call priced continuously at the shifted barrier: an
/// approximation to monitoring on `steps` equally spaced dates, with no
/// sampling error. The error grows as the barrier approaches spot and as
/// monitoring gets sparser, and it can exceed the Monte Carlo standard error of
/// price() on coarse grids near the barrier — check it against a discrete price
/// before quoting it.
inline double down_and_out_call_bgk(const BarrierOption& o, int steps) {
    BarrierOption shifted = o;
    shifted.barrier = bgk_shifted_barrier(o.barrier, o.volatility, o.maturity, steps, false);
    return down_and_out_call(shifted);
}

} // namespace simd_mc::analytic
