#include <simd_mc/simd_mc.hpp>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace simd_mc::structured;

// The vectorised engine (simd::price_phoenix / simd::price_rainbow) is checked
// against the same references as the scalar engine: the Stulz closed form for
// the two-asset best-of call, a hand-computed zero-volatility cashflow, and
// cross-engine agreement for Phoenix. All seeds are fixed, so every bound below
// is deterministic on a given build, not a sampling gamble.

static PhoenixTerms phoenix_terms(std::vector<double> autocall) {
    return PhoenixTerms{.reference_spots = {100, 100},
                        .observation_times = {0.25, 0.5, 0.75, 1.0},
                        .payment_times = {0.25, 0.5, 0.75, 1.0},
                        .coupon_barriers = {0.7, 0.7, 0.7, 0.7},
                        .coupon_rates = {0.02, 0.02, 0.02, 0.02},
                        .autocall_barriers = std::move(autocall),
                        .notional = 100, .downside_barrier = 0.6, .memory = true};
}

int main() {
    // ---- zero-volatility deterministic cashflows ---------------------------
    Market flat{{100, 100}, {0, 0}, {0, 0}, {{1, 0}, {0, 1}}, 0.05};

    // Phoenix: spot at t=0.25 is 100*exp(0.05*0.25) > 100, so it autocalls at
    // the first observation. Payoff (100 + 100*2%) discounted to 0.25.
    auto ph = simd::price_phoenix(flat, std::vector{phoenix_terms({1.0, 1.0, 1.0, 1.0})}, 4097, 42);
    const double ph_expected = (100.0 + 2.0) * std::exp(-0.05 * 0.25);
    assert(std::abs(ph[0].mean - ph_expected) < 1e-3);
    assert(ph[0].std_error == 0.0);

    // Rainbow: best-of call, zero vol -> spot 100*exp(0.05) at maturity.
    RainbowTerms rt{.reference_spots = {100, 100}, .maturity = 1, .payment_time = 1,
                    .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    auto rb = simd::price_rainbow(flat, std::vector{rt}, 4097, 42);
    const double rb_expected = 100.0 * (1.0 - std::exp(-0.05));
    assert(std::abs(rb[0].mean - rb_expected) < 1e-3);
    assert(rb[0].std_error == 0.0);

    // ---- two-asset rainbow vs the Stulz closed form ------------------------
    Market m{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
    std::vector<RainbowTerms> strikes;
    for (int i = 0; i < 8; ++i)
        strikes.push_back({.reference_spots = {100, 100}, .maturity = 1, .payment_time = 1,
                           .strike = 1.0 + 0.01 * i, .notional = 100, .best_of = true, .is_call = true});
    auto r = simd::price_rainbow(m, strikes, 100000, 42);
    // Stulz(1982) at continuous 5%: 15.518527745 for K=100 and 11.141197821 for K=107.
    assert(std::abs(r[0].mean - 15.518527745) < 6.0 * r[0].std_error);
    assert(std::abs(r[7].mean - 11.141197821) < 6.0 * r[7].std_error);
    // paired differences are small relative to the per-quote error
    assert(r[7].difference_std_error < r[7].std_error);

    // ---- Phoenix agrees with the scalar double engine ----------------------
    std::vector<Phoenix> scalar_products;
    std::vector<PhoenixTerms> simd_terms;
    for (int i = 0; i < 8; ++i) {
        auto t = phoenix_terms({1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i});
        scalar_products.emplace_back(t);
        simd_terms.push_back(t);
    }
    auto scalar_quote = price(m, scalar_products, 100000, 42, 1);
    auto simd_quote = simd::price_phoenix(m, simd_terms, 100000, 42);
    for (int i = 0; i < 8; ++i) {
        const double combined = std::sqrt(scalar_quote[i].std_error * scalar_quote[i].std_error +
                                          simd_quote[i].std_error * simd_quote[i].std_error);
        assert(std::abs(scalar_quote[i].mean - simd_quote[i].mean) < 5.0 * combined);
    }

    // ---- determinism --------------------------------------------------------
    auto again = simd::price_rainbow(m, strikes, 100000, 42);
    for (int i = 0; i < 8; ++i) {
        assert(again[i].mean == r[i].mean);
        assert(again[i].std_error == r[i].std_error);
        assert(again[i].difference == r[i].difference);
        assert(again[i].difference_std_error == r[i].difference_std_error);
    }

    // Worker count must not change the result: each block owns its RNG stream.
    for (int workers : {1, 2, 4}) {
        auto parallel_rainbow = simd::price_rainbow(m, strikes, 100000, 42, workers);
        auto parallel_phoenix = simd::price_phoenix(m, simd_terms, 100000, 42, workers);
        auto serial_phoenix = simd::price_phoenix(m, simd_terms, 100000, 42, 1);
        for (int i = 0; i < 8; ++i) {
            assert(parallel_rainbow[i].mean == r[i].mean);
            assert(parallel_phoenix[i].mean == serial_phoenix[i].mean);
            assert(parallel_phoenix[i].std_error == serial_phoenix[i].std_error);
        }
    }

    // ---- scope guards ------------------------------------------------------
    bool threw = false;
    try { (void)simd::price_rainbow(Market{{100}, {0.2}, {0}, {{1}}, 0.05}, std::vector{rt}, 100); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    threw = false;
    auto staggered = phoenix_terms({1.0, 1.0, 1.0, 1.0});
    staggered.observation_times = {0.5, 1.0};
    staggered.payment_times = {0.5, 1.0};
    staggered.coupon_barriers = {0.7, 0.7};
    staggered.coupon_rates = {0.02, 0.02};
    staggered.autocall_barriers = {1.0, 1.0};
    try { (void)simd::price_phoenix(m, std::vector{phoenix_terms({1.0, 1.0, 1.0, 1.0}), staggered}, 100); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    // Every quote must have exactly two references, including later quotes.
    for (int count : {1, 3}) {
        auto bad_r = rt; bad_r.reference_spots.resize(count, 100);
        auto bad_p = phoenix_terms({0, 0, 0, 0}); bad_p.reference_spots.resize(count, 100);
        bool rbad = false, pbad = false;
        try { (void)simd::price_rainbow(m, std::vector{rt, bad_r}, 2); } catch (const std::invalid_argument&) { rbad = true; }
        try { (void)simd::price_phoenix(m, std::vector{phoenix_terms({0, 0, 0, 0}), bad_p}, 2); } catch (const std::invalid_argument&) { pbad = true; }
        assert(rbad && pbad);
    }
    auto threshold = phoenix_terms({0, 0, 0, 0});
    threshold.coupon_barriers.assign(4, 1.000000001);
    Market still{{100, 100}, {0, 0.2}, {0, 0}, {{1, 0}, {0, 1}}, 0};
    auto accurate = simd::price_phoenix(still, std::vector{threshold}, 512, 42, 2);
    auto scalar_threshold = price(still, std::vector{Phoenix(threshold)}, 512, 42, 2);
    assert(accurate[0].mean == scalar_threshold[0].mean);
    auto huge = m; huge.spots[0] = 1e100;
    bool overflow = false;
    try { (void)simd::price_rainbow(huge, std::vector{rt}, 2); } catch (const std::exception&) { overflow = true; }
    assert(overflow);
    assert(simd::detail_simd::group_count(std::numeric_limits<std::size_t>::max()) ==
           (std::numeric_limits<std::size_t>::max() - 1) / 256 + 1);

    for (double extreme : {1e100, 1e-100}) {
        auto bad = rt; bad.reference_spots[0] = extreme;
        bool rejected = false;
        try { (void)simd::price_rainbow(m, std::vector{bad}, 2, 42, 2); }
        catch (const std::exception&) { rejected = true; }
        assert(rejected);
    }
    auto extreme_rate = m; extreme_rate.rate = -1000;
    bool rate_rejected = false;
    try { (void)simd::price_rainbow(extreme_rate, std::vector{rt}, 2, 42, 2); }
    catch (const std::exception&) { rate_rejected = true; }
    assert(rate_rejected);
    auto huge_notional = rt; huge_notional.notional = 3e38; huge_notional.strike = 100; huge_notional.is_call = false;
    bool payoff_rejected = false;
    try { (void)simd::price_rainbow(m, std::vector{huge_notional}, 8, 42, 2); }
    catch (const std::exception&) { payoff_rejected = true; }
    assert(payoff_rejected);

}
