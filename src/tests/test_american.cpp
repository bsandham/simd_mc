#include "simd_mc/lattice/american.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

using simd_mc::lattice::AmericanOption;
using simd_mc::lattice::price_american;
using simd_mc::payoffs::OptionType;

static double intrinsic(OptionType type, double spot, double strike) {
    return std::max(type == OptionType::Call ? spot - strike : strike - spot, 0.0);
}

// Direct scalar CRR recursion; independently computes node spots at each level.
static double scalar_crr(const AmericanOption& o) {
    const double dt = o.maturity / static_cast<double>(o.steps);
    const double up = std::exp(o.volatility * std::sqrt(dt));
    const double down = 1.0 / up;
    const double p = (std::exp((o.rate - o.dividend) * dt) - down) / (up - down);
    const double discount = std::exp(-o.rate * dt);
    std::vector<double> values(o.steps + 1);
    for (std::size_t i = 0; i <= o.steps; ++i)
        values[i] = intrinsic(o.type, o.spot * std::pow(up, static_cast<double>(i)) *
                              std::pow(down, static_cast<double>(o.steps - i)), o.strike);
    for (std::size_t level = o.steps; level-- > 0;) {
        for (std::size_t i = 0; i <= level; ++i) {
            const double spot = o.spot * std::pow(up, static_cast<double>(i)) *
                                std::pow(down, static_cast<double>(level - i));
            values[i] = std::max(intrinsic(o.type, spot, o.strike),
                                 discount * ((1 - p) * values[i] + p * values[i + 1]));
        }
    }
    return values[0];
}

static double european_call(const AmericanOption& o) {
    const double s = o.volatility * std::sqrt(o.maturity);
    const double d1 = (std::log(o.spot / o.strike) +
                       (o.rate - o.dividend + o.volatility * o.volatility / 2) * o.maturity) / s;
    const auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    return o.spot * std::exp(-o.dividend * o.maturity) * cdf(d1) -
           o.strike * std::exp(-o.rate * o.maturity) * cdf(d1 - s);
}

static void rejects(const AmericanOption& o) {
    bool threw = false;
    try { (void)price_american(o); }
    catch (const std::exception&) { threw = true; }
    assert(threw);
}

int main() {
    const AmericanOption base{OptionType::Call, 100, 100, 0.05, 0, 0.2, 1, 1};
    const double up = std::exp(0.2);
    const double down = 1 / up;
    const double p = (std::exp(0.05) - down) / (up - down);
    const double expected = std::exp(-0.05) * p * (100 * up - 100);
    assert(std::abs(price_american(base) - expected) < 1e-10);

    auto call = base;
    call.steps = 1000;
    assert(std::abs(price_american(call) - european_call(call)) < 0.003);
    const double value = price_american(call);
    assert(price_american(call) == value);

    auto put = base;
    put.type = OptionType::Put;
    put.spot = 50;
    put.steps = 100;
    assert(std::abs(price_american(put) - 50.0) < 1e-10);
    auto dividend_call = base;
    dividend_call.spot = 150;
    dividend_call.dividend = 0.3;
    dividend_call.steps = 100;
    assert(std::abs(price_american(dividend_call) - 50.0) < 1e-10);

    // Cover rows below, at and above the common 4-, 8- and 16-lane widths.
    for (auto type : {OptionType::Call, OptionType::Put}) {
        for (std::size_t steps : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 101U}) {
            auto o = base;
            o.type = type;
            o.spot = 93;
            o.dividend = 0.03;
            o.steps = steps;
            assert(std::abs(price_american(o) - scalar_crr(o)) < 1e-9);
        }
    }

    auto zero_vol = base;
    zero_vol.type = OptionType::Put;
    zero_vol.spot = 80;
    zero_vol.volatility = 0;
    zero_vol.steps = 10;
    assert(std::abs(price_american(zero_vol) - 20) < 1e-10);
    auto expiry = base;
    expiry.maturity = 0;
    expiry.spot = 120;
    assert(std::abs(price_american(expiry) - 20) < 1e-10);

    auto invalid = base;
    invalid.steps = 0;
    rejects(invalid);
    invalid = base; invalid.steps = std::numeric_limits<std::size_t>::max(); rejects(invalid);
    invalid = base; invalid.spot = 0; rejects(invalid);
    invalid = base; invalid.strike = -1; rejects(invalid);
    invalid = base; invalid.volatility = -0.2; rejects(invalid);
    invalid = base; invalid.maturity = -1; rejects(invalid);
    invalid = base; invalid.type = static_cast<OptionType>(-1); rejects(invalid);
    invalid = base; invalid.rate = 5; rejects(invalid); // invalid risk-neutral probability
    for (double bad : {std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        invalid = base; invalid.spot = bad; rejects(invalid);
        invalid = base; invalid.strike = bad; rejects(invalid);
        invalid = base; invalid.rate = bad; rejects(invalid);
        invalid = base; invalid.dividend = bad; rejects(invalid);
        invalid = base; invalid.volatility = bad; rejects(invalid);
        invalid = base; invalid.maturity = bad; rejects(invalid);
    }
}
