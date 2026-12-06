#pragma once

#include "../payoffs/european.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <experimental/simd>
#include <limits>
#include <stdexcept>
#include <vector>

namespace simd_mc::lattice {

/// Parameters for an American vanilla option on a dividend-paying GBM asset.
struct AmericanOption {
    payoffs::OptionType type = payoffs::OptionType::Call;
    double spot = 100.0;
    double strike = 100.0;
    double rate = 0.05;
    double dividend = 0.0;
    double volatility = 0.2;
    double maturity = 1.0;
    std::size_t steps = 1000;
};

namespace detail {
// Bit inspection remains valid when callers compile with -ffast-math.
inline bool finite(double x) {
    return (std::bit_cast<std::uint64_t>(x) & UINT64_C(0x7ff0000000000000)) !=
           UINT64_C(0x7ff0000000000000);
}
inline double intrinsic(const AmericanOption& o, double s) {
    return std::max(o.type == payoffs::OptionType::Call ? s - o.strike : o.strike - s, 0.0);
}
} // namespace detail

/// Cox–Ross–Rubinstein lattice with exercise at every grid date.
/// Throws for invalid parameters or a grid outside representable numerical range.
inline double price_american(const AmericanOption& o) {
    if (!detail::finite(o.spot) || !detail::finite(o.strike) ||
        !detail::finite(o.rate) || !detail::finite(o.dividend) ||
        !detail::finite(o.volatility) || !detail::finite(o.maturity) ||
        o.spot <= 0 || o.strike <= 0 || o.volatility < 0 || o.maturity < 0 ||
        o.steps == 0 || (o.type != payoffs::OptionType::Call && o.type != payoffs::OptionType::Put))
        throw std::invalid_argument("invalid American option parameters");
    if (o.maturity == 0) return detail::intrinsic(o, o.spot);

    using V = std::experimental::native_simd<double>;
    constexpr std::size_t width = V::size();
    if (o.steps > std::numeric_limits<std::size_t>::max() - 2 * width - 1)
        throw std::overflow_error("American lattice size out of range");
    const double n = static_cast<double>(o.steps);
    const double dt = o.maturity / n;
    const double drift = o.rate - o.dividend;
    const double log_spot = std::log(o.spot);
    const double log_min = std::log(std::numeric_limits<double>::min());
    const double log_max = std::log(std::numeric_limits<double>::max());
    const double carry = drift * o.maturity;
    const double discount_log = -o.rate * o.maturity;
    if (!detail::finite(drift) || !detail::finite(carry) || !detail::finite(discount_log) ||
        dt <= 0 || !detail::finite(dt) ||
        discount_log < log_min || discount_log > log_max)
        throw std::overflow_error("American lattice time or discount out of range");

    if (o.volatility == 0) {
        if (log_spot + std::min(0.0, carry) < log_min ||
            log_spot + std::max(0.0, carry) > log_max ||
            std::log(std::max(o.spot, o.strike)) + std::max(0.0, discount_log) > log_max)
            throw std::overflow_error("deterministic lattice out of range");
        double best = detail::intrinsic(o, o.spot);
        for (std::size_t i = 1; i <= o.steps; ++i) {
            double fraction = static_cast<double>(i) / n;
            double s = std::exp(log_spot + carry * fraction);
            double value = std::exp(discount_log * fraction) * detail::intrinsic(o, s);
            if (!detail::finite(value)) throw std::overflow_error("American price out of range");
            best = std::max(best, value);
        }
        return best;
    }

    const double jump = o.volatility * std::sqrt(dt);
    const double extent = n * jump;
    const double prob_arg = drift * dt + jump;
    if (!detail::finite(jump) || jump <= 0 || !detail::finite(extent) ||
        !detail::finite(prob_arg) || log_spot - extent < log_min ||
        log_spot + extent > log_max || 2 * jump > log_max ||
        std::log(std::max(o.spot, o.strike)) + extent + std::max(0.0, discount_log) > log_max)
        throw std::overflow_error("American lattice stock range out of bounds");
    if (prob_arg < 0 || prob_arg > 2 * jump)
        throw std::invalid_argument("CRR grid has invalid risk-neutral probability");
    const double u = std::exp(jump);
    if (u <= 1.0) throw std::overflow_error("American lattice jump is not representable");
    const double p = std::expm1(prob_arg) / std::expm1(2 * jump);
    const double discount = std::exp(-o.rate * dt);
    if (!detail::finite(p) || !detail::finite(discount) || discount <= 0)
        throw std::overflow_error("American lattice weights out of range");

    // Extra lanes allow every row, including its tail, to use full-width loads.
    const std::size_t padded = o.steps + width + 1;
    std::vector<double> stocks(padded, 0.0), values(padded, 0.0);
    for (std::size_t j = 0; j <= o.steps; ++j) {
        const double exponent = (2.0 * static_cast<double>(j) - n) * jump;
        stocks[j] = std::exp(log_spot + exponent);
        values[j] = detail::intrinsic(o, stocks[j]);
    }
    const V vu(u), vd(discount), vp(p), vq(1.0 - p), strike(o.strike), zero(0.0);
    const bool call = o.type == payoffs::OptionType::Call;
    for (std::size_t row = o.steps; row-- > 0;) {
        for (std::size_t j = 0; j <= row; j += width) {
            V s(&stocks[j], std::experimental::element_aligned);
            V down(&values[j], std::experimental::element_aligned);
            V up(&values[j + 1], std::experimental::element_aligned);
            s *= vu;
            const V exercise = std::experimental::max(call ? s - strike : strike - s, zero);
            const V value = std::experimental::max(exercise, vd * (vq * down + vp * up));
            s.copy_to(&stocks[j], std::experimental::element_aligned);
            value.copy_to(&values[j], std::experimental::element_aligned);
        }
    }
    if (!detail::finite(values[0])) throw std::overflow_error("American price out of range");
    return std::max(values[0], detail::intrinsic(o, o.spot));
}

} // namespace simd_mc::lattice
