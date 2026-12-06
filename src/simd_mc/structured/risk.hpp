#pragma once

#include "engine.hpp"
#include <utility>

namespace simd_mc::structured {

struct SpotDeltaResult {
    double delta = 0.0;
    double std_error = 0.0;
};

namespace detail {
struct SpotBump {
    double lower;
    double upper;
    double denominator;
};

inline SpotBump validate_spot_bump(const Market& market, std::size_t asset, double relative_bump) {
    volatile double rounded_upper = 1.0 + relative_bump;
    volatile double rounded_lower = 1.0 - relative_bump;
    if (asset >= market.spots.size() || !engine_finite(relative_bump) ||
        relative_bump <= 0 || relative_bump >= 1 ||
        rounded_upper == 1.0 || rounded_lower == 1.0)
        throw std::invalid_argument("invalid spot delta asset or relative bump");
    const double spot = market.spots[asset];
    const double lower = spot * rounded_lower;
    const double upper = spot * rounded_upper;
    const double denominator = 2.0 * relative_bump * spot;
    if (!engine_finite(spot) || spot <= 0 || !engine_finite(lower) ||
        !engine_finite(upper) || lower <= 0 || lower == spot || upper == spot || lower == upper ||
        !engine_finite(denominator) || denominator <= 0)
        throw std::invalid_argument("invalid bumped spots");
    return {rounded_lower, rounded_upper, denominator};
}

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

namespace scalar {
// Relative bump of the initial spot, holding contractual reference levels fixed.
template<class Product>
SpotDeltaResult spot_delta(const Market& market, Product product, std::size_t asset,
                           double relative_bump, std::size_t paths,
                           std::uint64_t seed = 42, int workers = 0) {
    const auto bump = detail::validate_spot_bump(market, asset, relative_bump);
    using Adapter = detail::ScaledSpotProduct<Product>;
    auto quotes = scalar::price(market, std::vector<Adapter>{Adapter(product, asset, bump.lower),
                                                     Adapter(std::move(product), asset, bump.upper)},
                        paths, seed, workers);
    SpotDeltaResult result{quotes[1].difference / bump.denominator,
                           quotes[1].difference_std_error / bump.denominator};
    if (!detail::engine_finite(result.delta) || !detail::engine_finite(result.std_error))
        throw std::overflow_error("spot delta statistics overflow");
    return result;
}

} // namespace scalar

namespace simd {
namespace detail_risk {
template<class Terms, class Price>
SpotDeltaResult spot_delta_impl(const Market& market, Terms terms, std::size_t asset,
                                double relative_bump, std::size_t paths,
                                std::uint64_t seed, int workers, Price price_fn) {
    const auto bump = structured::detail::validate_spot_bump(market, asset, relative_bump);
    if (market.spots.size() != 2 || terms.reference_spots.size() != 2)
        throw std::invalid_argument("simd prototype requires two assets and references");
    const double reference = terms.reference_spots[asset];
    if (!structured::detail::engine_finite(reference) || reference <= 0)
        throw std::invalid_argument("invalid reference spot");
    Terms lower = terms, upper = std::move(terms);
    lower.reference_spots[asset] = reference / bump.lower;
    upper.reference_spots[asset] = reference / bump.upper;
    if (!structured::detail::engine_finite(lower.reference_spots[asset]) ||
        !structured::detail::engine_finite(upper.reference_spots[asset]) ||
        lower.reference_spots[asset] <= 0 || upper.reference_spots[asset] <= 0)
        throw detail_simd::RangeError("invalid bumped references");
    const float base_inv = detail_simd::f(1.0 / reference);
    const float lower_inv = detail_simd::f(1.0 / lower.reference_spots[asset]);
    const float upper_inv = detail_simd::f(1.0 / upper.reference_spots[asset]);
    if (base_inv == 0 || lower_inv == 0 || upper_inv == 0 ||
        base_inv == lower_inv || base_inv == upper_inv || lower_inv == upper_inv)
        throw detail_simd::RangeError("spot delta bump is not representable in SIMD precision");
    auto quotes = price_fn(market, std::vector<Terms>{std::move(lower), std::move(upper)}, paths, seed, workers);
    SpotDeltaResult result{quotes[1].difference / bump.denominator,
                           quotes[1].difference_std_error / bump.denominator};
    if (!structured::detail::engine_finite(result.delta) || !structured::detail::engine_finite(result.std_error))
        throw std::overflow_error("spot delta statistics overflow");
    return result;
}
} // namespace detail_risk

inline SpotDeltaResult spot_delta(const Market& market, PhoenixTerms terms, std::size_t asset,
                                  double bump, std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    return detail_risk::spot_delta_impl(market, std::move(terms), asset, bump, paths, seed, workers, price_phoenix);
}
inline SpotDeltaResult spot_delta(const Market& market, RainbowTerms terms, std::size_t asset,
                                  double bump, std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    return detail_risk::spot_delta_impl(market, std::move(terms), asset, bump, paths, seed, workers, price_rainbow);
}
} // namespace simd

namespace detail {
template<class Product>
SpotDeltaResult builtin_spot_delta(const Market& market, Product product, std::size_t asset,
                                   double bump, std::size_t paths, std::uint64_t seed, int workers) {
    if (market.spots.size() == 2 && product.asset_count() == 2) {
        try { return simd::spot_delta(market, product.terms(), asset, bump, paths, seed, workers); }
        catch (const simd::detail_simd::RangeError&) {}
        catch (const simd::detail_simd::EvolutionRangeError&) {}
    }
    return scalar::spot_delta(market, std::move(product), asset, bump, paths, seed, workers);
}
 } // namespace detail

template<class Product>
SpotDeltaResult spot_delta(const Market& market, Product product, std::size_t asset,
                           double bump, std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    if constexpr (std::is_same_v<Product, Phoenix> || std::is_same_v<Product, Rainbow>)
        return detail::builtin_spot_delta(market, std::move(product), asset, bump, paths, seed, workers);
    else
        return scalar::spot_delta(market, std::move(product), asset, bump, paths, seed, workers);
}
} // namespace simd_mc::structured
