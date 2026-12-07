#pragma once

#include <simd_mc/structured/products.hpp>
#include <simd_mc/structured/engine.hpp>
#include <chrono>
#include <cmath>
#include <map>

namespace simd_mc::structured {

// Dates must already reflect the contract's business-day adjustments. The
// floating-point schedule in terms is replaced by these contractual dates.
struct DatedPhoenixTerms {
    PhoenixTerms terms;
    std::vector<std::chrono::sys_days> observation_dates;
    std::vector<std::chrono::sys_days> payment_dates;
};
using PhoenixFixings = std::map<std::chrono::sys_days, std::vector<double>>;

struct PhoenixLifecycleQuote {
    double value = 0;
    double std_error = 0;
    double known_unpaid_pv = 0;
    bool terminated = false;
};

namespace detail {
inline double act365(std::chrono::sys_days from, std::chrono::sys_days to) {
    return static_cast<double>((static_cast<long double>(to.time_since_epoch().count()) -
                                static_cast<long double>(from.time_since_epoch().count())) / 365.0L);
}
class SeasonedPhoenix {
public:
    SeasonedPhoenix(Phoenix baseline, std::size_t offset, std::vector<double> times,
                    std::vector<double> payments)
        : baseline_(std::move(baseline)), current_(baseline_), offset_(offset),
          times_(std::move(times)), payments_(std::move(payments)) {}
    std::size_t asset_count() const { return baseline_.asset_count(); }
    const std::vector<double>& observation_times() const { return times_; }
    void reset() { current_ = baseline_; }
    Cashflow observe(std::size_t i, std::span<const double> spots) {
        auto flow = current_.observe(offset_ + i, spots);
        flow.payment_time = payments_.at(i);
        return flow;
    }
private:
    Phoenix baseline_, current_;
    std::size_t offset_;
    std::vector<double> times_, payments_;
};
struct LifecycleSetup {
    Phoenix replay;
    PhoenixLifecycleQuote result;
    std::size_t next;
    std::vector<double> times, payments;
};

// End-of-day valuation: observations on valuation_date are historical, and
// payments on valuation_date are settled. Future dates use ACT/365F.
inline LifecycleSetup prepare_phoenix_lifecycle(
        DatedPhoenixTerms dated, std::chrono::sys_days valuation_date,
        const PhoenixFixings& fixings, const Market& market, std::size_t paths,
        int workers) {
    const auto n = dated.observation_dates.size();
    detail::require(n > 0 && dated.payment_dates.size() == n, "invalid dated Phoenix schedule sizes");
    // Use a fixed positive origin; Phoenix enforces schedule and payoff validity.
    const auto origin = dated.observation_dates.front();
    dated.terms.observation_times.clear();
    dated.terms.payment_times.clear();
    for (std::size_t i = 0; i < n; ++i) {
        dated.terms.observation_times.push_back(1.0 + detail::act365(origin, dated.observation_dates[i]));
        dated.terms.payment_times.push_back(1.0 + detail::act365(origin, dated.payment_dates[i]));
    }
    Phoenix replay(std::move(dated.terms));
    detail::factor(market);
    detail::require(paths >= 2 && workers >= 0 && replay.asset_count() == market.spots.size(),
                    "invalid simulation parameters or asset dimensions");
    PhoenixLifecycleQuote result;
    std::size_t next = 0;
    for (; next < n && dated.observation_dates[next] <= valuation_date; ++next) {
        auto it = fixings.find(dated.observation_dates[next]);
        detail::require(it != fixings.end(), "missing historical Phoenix fixing");
        const auto flow = replay.observe(next, it->second);
        detail::require(detail::engine_finite(flow.amount), "historical cashflow overflow");
        if (dated.payment_dates[next] > valuation_date) {
            const double pv = flow.amount * std::exp(-market.rate * detail::act365(valuation_date, dated.payment_dates[next]));
            result.known_unpaid_pv += pv;
            detail::require(detail::engine_finite(pv) && detail::engine_finite(result.known_unpaid_pv), "known cashflow valuation overflow");
        }
        if (flow.terminated) { result.terminated = true; ++next; break; }
    }
    result.value = result.known_unpaid_pv;
    std::vector<double> times, payments;
    if (!result.terminated) {
        for (std::size_t i = next; i < n; ++i) {
            times.push_back(detail::act365(valuation_date, dated.observation_dates[i]));
            payments.push_back(detail::act365(valuation_date, dated.payment_dates[i]));
        }
    }
    return {std::move(replay), result, next, std::move(times), std::move(payments)};
}
} // namespace detail

namespace scalar {
inline PhoenixLifecycleQuote price_phoenix_lifecycle(
        DatedPhoenixTerms dated, std::chrono::sys_days valuation_date,
        const PhoenixFixings& fixings, const Market& market, std::size_t paths,
        std::uint64_t seed = 42, int workers = 0) {
    auto setup = detail::prepare_phoenix_lifecycle(
        std::move(dated), valuation_date, fixings, market, paths, workers);
    auto& result = setup.result;
    if (!result.terminated) {
        auto quote = scalar::price(market, std::vector{detail::SeasonedPhoenix(
            std::move(setup.replay), setup.next, std::move(setup.times),
            std::move(setup.payments))}, paths, seed, workers).front();
        result.value += quote.mean;
        result.std_error = quote.std_error;
        detail::require(detail::engine_finite(result.value), "lifecycle value overflow");
    }
    return result;
}

} // namespace scalar

namespace simd {
inline PhoenixLifecycleQuote price_phoenix_lifecycle(
        DatedPhoenixTerms dated, std::chrono::sys_days valuation_date,
        const PhoenixFixings& fixings, const Market& market, std::size_t paths,
        std::uint64_t seed = 42, int workers = 0) {
    auto setup = detail::prepare_phoenix_lifecycle(
        std::move(dated), valuation_date, fixings, market, paths, workers);
    detail::require(setup.replay.asset_count() == 2, "simd prototype requires two assets");
    auto& result = setup.result;
    if (!result.terminated) {
        auto terms = setup.replay.terms();
        auto trim = [next = setup.next](auto& v) { v.erase(v.begin(), v.begin() + next); };
        trim(terms.coupon_rates);
        trim(terms.coupon_barriers);
        trim(terms.autocall_barriers);
        if (!terms.autocall_premium_rates.empty()) trim(terms.autocall_premium_rates);
        terms.observation_times = std::move(setup.times);
        terms.payment_times = std::move(setup.payments);
        if (terms.memory) {
            terms.coupon_rates.front() += setup.replay.accrued_coupon_rate();
            detail::require(detail::engine_finite(terms.coupon_rates.front()), "historical coupon overflow");
        }
        auto quote = price_phoenix(market, std::vector{std::move(terms)}, paths, seed, workers).front();
        result.value += quote.mean;
        result.std_error = quote.std_error;
        detail::require(detail::engine_finite(result.value), "lifecycle value overflow");
    }
    return result;
}
} // namespace simd

inline PhoenixLifecycleQuote price_phoenix_lifecycle(
        DatedPhoenixTerms dated, std::chrono::sys_days valuation_date,
        const PhoenixFixings& fixings, const Market& market, std::size_t paths,
        std::uint64_t seed = 42, int workers = 0) {
    if (market.spots.size() == 2 && dated.terms.reference_spots.size() == 2) {
        try { return simd::price_phoenix_lifecycle(dated, valuation_date, fixings, market, paths, seed, workers); }
        catch (const simd::detail_simd::RangeError&) {}
        catch (const simd::detail_simd::EvolutionRangeError&) {}
    }
    return scalar::price_phoenix_lifecycle(std::move(dated), valuation_date, fixings, market, paths, seed, workers);
}
} // namespace simd_mc::structured
