#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simd_mc::structured {

// A payment can be deferred beyond its observation date. A terminated product
// must not be observed again until reset() is called.
struct Cashflow {
    double amount = 0.0;
    double payment_time = 0.0;
    bool terminated = false;
};

namespace detail {
// std::isfinite can be optimised away under the library's -ffast-math flags.
inline bool finite(double x) {
    return (std::bit_cast<std::uint64_t>(x) & UINT64_C(0x7ff0000000000000)) !=
           UINT64_C(0x7ff0000000000000);
}
inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
inline void references(const std::vector<double>& values) {
    require(!values.empty(), "at least one reference spot is required");
    for (double x : values) require(finite(x) && x > 0, "invalid reference spot");
}
inline void observation(std::size_t i, std::size_t expected, bool done,
                        std::span<const double> spots, std::size_t count) {
    require(!done && i == expected, "observations must be sequential and stop on termination");
    require(spots.size() == count, "wrong number of spots");
    for (double x : spots) require(finite(x) && x >= 0, "invalid spot");
}
} // namespace detail

struct BufferedPrincipal {
    double buffer = 0;
    double participation = 1;
};

struct PhoenixTerms {
    std::vector<double> reference_spots;
    std::vector<double> observation_times;
    std::vector<double> payment_times;
    std::vector<double> coupon_barriers;
    std::vector<double> coupon_rates;
    // Zero disables autocall at that observation.
    std::vector<double> autocall_barriers;
    double notional = 1.0;
    double downside_barrier = 0.0;
    bool memory = false;
    std::vector<double> autocall_premium_rates{};
    std::optional<BufferedPrincipal> maturity_buffer{};
};

class Phoenix {
public:
    explicit Phoenix(PhoenixTerms terms) : terms_(std::move(terms)) {
        detail::references(terms_.reference_spots);
        const auto n = terms_.observation_times.size();
        detail::require(n > 0 && terms_.payment_times.size() == n &&
                        terms_.coupon_barriers.size() == n && terms_.coupon_rates.size() == n &&
                        terms_.autocall_barriers.size() == n &&
                        (terms_.autocall_premium_rates.empty() || terms_.autocall_premium_rates.size() == n),
                        "invalid Phoenix schedule sizes");
        detail::require(detail::finite(terms_.notional) && terms_.notional > 0 &&
                        detail::finite(terms_.downside_barrier) && terms_.downside_barrier >= 0,
                        "invalid Phoenix principal terms");
        if (terms_.maturity_buffer) {
            const auto& b = *terms_.maturity_buffer;
            detail::require(terms_.downside_barrier == 0 && detail::finite(b.buffer) &&
                            b.buffer >= 0 && b.buffer <= 1 && detail::finite(b.participation) &&
                            b.participation > 0, "invalid Phoenix buffer terms");
        }
        double previous = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double t = terms_.observation_times[i], p = terms_.payment_times[i];
            detail::require(detail::finite(t) && t > previous && detail::finite(p) && p >= t,
                            "invalid Phoenix schedule");
            detail::require(detail::finite(terms_.coupon_barriers[i]) && terms_.coupon_barriers[i] >= 0 &&
                            detail::finite(terms_.coupon_rates[i]) && terms_.coupon_rates[i] >= 0 &&
                            detail::finite(terms_.autocall_barriers[i]) && terms_.autocall_barriers[i] >= 0,
                            "invalid Phoenix barrier or coupon");
            if (!terms_.autocall_premium_rates.empty())
                detail::require(detail::finite(terms_.autocall_premium_rates[i]) &&
                                terms_.autocall_premium_rates[i] >= 0, "invalid Phoenix autocall premium");
            previous = t;
        }
    }
    std::size_t asset_count() const { return terms_.reference_spots.size(); }
    const std::vector<double>& observation_times() const { return terms_.observation_times; }
    const PhoenixTerms& terms() const { return terms_; }
    double accrued_coupon_rate() const { return accrued_; }
    void reset() { next_ = 0; accrued_ = 0; done_ = false; }
    Cashflow observe(std::size_t i, std::span<const double> spots) {
        detail::observation(i, next_, done_, spots, asset_count());
        double worst = spots[0] / terms_.reference_spots[0];
        for (std::size_t a = 1; a < spots.size(); ++a)
            worst = std::min(worst, spots[a] / terms_.reference_spots[a]);
        double coupon = 0;
        if (terms_.memory) accrued_ += terms_.coupon_rates[i];
        if (worst >= terms_.coupon_barriers[i]) {
            coupon = terms_.notional * (terms_.memory ? accrued_ : terms_.coupon_rates[i]);
            accrued_ = 0;
        }
        const bool called = terms_.autocall_barriers[i] > 0 && worst >= terms_.autocall_barriers[i];
        const bool maturity = i + 1 == terms_.observation_times.size();
        double principal = 0;
        if (called) {
            const double premium = terms_.autocall_premium_rates.empty() ? 0 : terms_.autocall_premium_rates[i];
            principal = terms_.notional * (1 + premium);
        } else if (maturity && terms_.maturity_buffer) {
            const auto& b = *terms_.maturity_buffer;
            principal = terms_.notional * std::max(0.0, 1 - b.participation * std::max((1 - b.buffer) - worst, 0.0));
        } else if (maturity) principal = terms_.notional * (worst < terms_.downside_barrier ? worst : 1.0);
        ++next_;
        done_ = called || maturity;
        return {coupon + principal, terms_.payment_times[i], done_};
    }
private:
    PhoenixTerms terms_;
    std::size_t next_ = 0;
    double accrued_ = 0;
    bool done_ = false;
};

struct RainbowTerms {
    std::vector<double> reference_spots;
    double maturity = 1.0;
    double payment_time = 1.0;
    double strike = 1.0;
    double notional = 1.0;
    bool best_of = true;
    bool is_call = true;
};

class Rainbow {
public:
    explicit Rainbow(RainbowTerms terms) : terms_(std::move(terms)), times_{terms_.maturity} {
        detail::references(terms_.reference_spots);
        detail::require(detail::finite(terms_.maturity) && terms_.maturity > 0 &&
                        detail::finite(terms_.payment_time) && terms_.payment_time >= terms_.maturity &&
                        detail::finite(terms_.strike) && terms_.strike >= 0 &&
                        detail::finite(terms_.notional) && terms_.notional > 0, "invalid rainbow terms");
    }
    std::size_t asset_count() const { return terms_.reference_spots.size(); }
    const std::vector<double>& observation_times() const { return times_; }
    const RainbowTerms& terms() const { return terms_; }
    void reset() { done_ = false; }
    Cashflow observe(std::size_t i, std::span<const double> spots) {
        detail::observation(i, 0, done_, spots, asset_count());
        double performance = spots[0] / terms_.reference_spots[0];
        for (std::size_t a = 1; a < spots.size(); ++a) {
            double ratio = spots[a] / terms_.reference_spots[a];
            performance = terms_.best_of ? std::max(performance, ratio) : std::min(performance, ratio);
        }
        done_ = true;
        return {terms_.notional * std::max(terms_.is_call ? performance - terms_.strike : terms_.strike - performance, 0.0), terms_.payment_time, true};
    }
private:
    RainbowTerms terms_;
    std::vector<double> times_;
    bool done_ = false;
};
} // namespace simd_mc::structured
