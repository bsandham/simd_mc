#pragma once

#include "engine_scalar.hpp"
#include "engine_simd.hpp"
#include <type_traits>

namespace simd_mc::structured {

namespace detail {
// A SIMD attempt either returns Simd-labelled quotes or throws a range
// error; every path below returns scalar::price results, which are
// labelled Scalar — so a silent fallback to the scalar engine is visible
// in the quote itself.
inline std::vector<QuoteResult> dispatch_price(const Market& market, std::vector<Phoenix> products,
                                      std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    if (market.spots.size() == 2 && !products.empty()) {
        std::vector<PhoenixTerms> terms;
        for (const auto& p : products) {
            if (p.asset_count() != 2 || p.terms().observation_times != products[0].terms().observation_times ||
                p.terms().payment_times != products[0].terms().payment_times)
                return scalar::price(market, std::move(products), paths, seed, workers);
            terms.push_back(p.terms());
        }
        try { return simd::price_phoenix(market, std::move(terms), paths, seed, workers); }
        catch (const simd::detail_simd::RangeError&) {}
        catch (const simd::detail_simd::EvolutionRangeError&) {}
    }
    return scalar::price(market, std::move(products), paths, seed, workers);
}
inline std::vector<QuoteResult> dispatch_price(const Market& market, std::vector<Rainbow> products,
                                      std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    if (market.spots.size() == 2 && !products.empty()) {
        std::vector<RainbowTerms> terms;
        for (const auto& p : products) {
            if (p.asset_count() != 2 || p.terms().maturity != products[0].terms().maturity ||
                p.terms().payment_time != products[0].terms().payment_time)
                return scalar::price(market, std::move(products), paths, seed, workers);
            terms.push_back(p.terms());
        }
        try { return simd::price_rainbow(market, std::move(terms), paths, seed, workers); }
        catch (const simd::detail_simd::RangeError&) {}
        catch (const simd::detail_simd::EvolutionRangeError&) {}
    }
    return scalar::price(market, std::move(products), paths, seed, workers);
}
} // namespace detail

template<class Product>
std::vector<QuoteResult> price(const Market& market, std::vector<Product> products,
                               std::size_t paths, std::uint64_t seed = 42, int workers = 0) {
    if constexpr (std::is_same_v<Product, Phoenix> || std::is_same_v<Product, Rainbow>)
        return detail::dispatch_price(market, std::move(products), paths, seed, workers);
    else
        return scalar::price(market, std::move(products), paths, seed, workers);
}
} // namespace simd_mc::structured
