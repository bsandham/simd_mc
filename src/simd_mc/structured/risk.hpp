#pragma once

#include "engine.hpp"
#include <utility>

namespace simd_mc::structured {

struct SpotDeltaResult {
    double delta = 0.0;
    double std_error = 0.0;
};

namespace detail {
// A separate product copy keeps path-dependent state independent for each bump.
template<class Product>
class ScaledSpotProduct {
public:
    ScaledSpotProduct(Product product, std::size_t asset, double scale)
        : product_(std::move(product)), asset_(asset), scale_(scale) {}
    std::size_t asset_count() const { return product_.asset_count(); }
    const auto& observation_times() const { return product_.observation_times(); }
    void reset() { product_.reset(); }
    auto observe(std::size_t index, std::span<const double> spots) {
        scaled_.assign(spots.begin(), spots.end());
        scaled_[asset_] *= scale_;
        if (!engine_finite(scaled_[asset_])) throw std::overflow_error("bumped spot overflow");
        return product_.observe(index, std::span<const double>(scaled_));
    }
private:
    Product product_;
    std::size_t asset_;
    double scale_;
    std::vector<double> scaled_;
};
} // namespace detail

// Relative bump of the initial spot, holding contractual reference levels fixed.
template<class Product>
SpotDeltaResult spot_delta(const Market& market, Product product, std::size_t asset,
                           double relative_bump, std::size_t paths,
                           std::uint64_t seed = 42, int workers = 0) {
    // Force rounding before checking that the bump changes both scales, even
    // when the caller compiles with fast-math reassociation enabled.
    volatile double rounded_upper = 1.0 + relative_bump;
    volatile double rounded_lower = 1.0 - relative_bump;
    if (asset >= market.spots.size() || !detail::engine_finite(relative_bump) ||
        relative_bump <= 0 || relative_bump >= 1 ||
        rounded_upper == 1.0 || rounded_lower == 1.0)
        throw std::invalid_argument("invalid spot delta asset or relative bump");
    const double spot = market.spots[asset];
    const double lower = spot * rounded_lower;
    const double upper = spot * rounded_upper;
    const double denominator = 2.0 * relative_bump * spot;
    if (!detail::engine_finite(spot) || spot <= 0 || !detail::engine_finite(lower) ||
        !detail::engine_finite(upper) || lower <= 0 || lower == spot || upper == spot || lower == upper ||
        !detail::engine_finite(denominator) || denominator <= 0)
        throw std::invalid_argument("invalid bumped spots");
    using Adapter = detail::ScaledSpotProduct<Product>;
    auto quotes = price(market, std::vector<Adapter>{Adapter(product, asset, rounded_lower),
                                                     Adapter(std::move(product), asset, rounded_upper)},
                        paths, seed, workers);
    SpotDeltaResult result{quotes[1].difference / denominator,
                           quotes[1].difference_std_error / denominator};
    if (!detail::engine_finite(result.delta) || !detail::engine_finite(result.std_error))
        throw std::overflow_error("spot delta statistics overflow");
    return result;
}
} // namespace simd_mc::structured
