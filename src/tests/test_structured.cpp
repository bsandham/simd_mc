#include <simd_mc/simd_mc.hpp>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace simd_mc::structured;

// A stateful fixture makes two paths hand-computable, including a staggered grid.
struct SequenceProduct {
    std::vector<double> times;
    std::vector<std::array<double, 2>> payments;
    std::size_t path = 0;
    std::size_t asset_count() const { return 1; }
    const std::vector<double>& observation_times() const { return times; }
    void reset() { ++path; }
    Cashflow observe(std::size_t i, std::span<const double>) {
        return {payments[i][(path - 1) % 2], times[i], i + 1 == times.size()};
    }
};

int main() {
    PhoenixTerms t{.reference_spots = {100, 200}, .observation_times = {1, 2, 3},
        .payment_times = {1.1, 2.1, 3.1}, .coupon_barriers = {.8, .8, .8},
        .coupon_rates = {.02, .03, .04}, .autocall_barriers = {0, 1, 1},
        .notional = 100, .downside_barrier = .6, .memory = true};
    Phoenix p(t);
    auto cf = p.observe(0, std::array{70., 200.});
    assert(cf.amount == 0 && !cf.terminated && cf.payment_time == 1.1);
    cf = p.observe(1, std::array{100., 200.});
    assert(std::abs(cf.amount - 105) < 1e-12 && cf.terminated && cf.payment_time == 2.1);
    p.reset();
    p.observe(0, std::array{70., 200.});
    p.observe(1, std::array{70., 200.});
    cf = p.observe(2, std::array{50., 200.});
    assert(cf.amount == 50 && cf.terminated);
    t.memory = false;
    Phoenix plain(t);
    plain.observe(0, std::array{70., 200.});
    cf = plain.observe(1, std::array{90., 200.});
    assert(std::abs(cf.amount - 3) < 1e-12 && !cf.terminated);
    cf = plain.observe(2, std::array{60., 200.});
    assert(cf.amount == 100 && cf.terminated); // barrier equality protects principal

    for (bool best : {false, true}) for (bool call : {false, true}) {
        Rainbow r({.reference_spots = {100, 200}, .maturity = 1, .payment_time = 1.2,
                   .strike = 1, .notional = 100, .best_of = best, .is_call = call});
        cf = r.observe(0, std::array{120., 160.});
        const double expected = best ? (call ? 20 : 0) : (call ? 0 : 20);
        assert(std::abs(cf.amount - expected) < 1e-12 && cf.terminated && cf.payment_time == 1.2);
        r.reset();
        assert(std::abs(r.observe(0, std::array{120., 160.}).amount - expected) < 1e-12);
    }
    for (double invalid : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        auto bad = t; bad.reference_spots[0] = invalid;
        bool threw = false;
        try { Phoenix ignored(bad); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        bad = t; bad.payment_times[0] = invalid;
        threw = false;
        try { Phoenix ignored(bad); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
    bool threw = false;
    try { p.reset(); p.observe(1, std::array{100., 200.}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    Market market{.spots = {100, 200}, .volatilities = {0, 0},
        .dividend_yields = {0, 0}, .correlation = {{1, .5}, {.5, 1}}, .rate = .05};
    Rainbow r({.reference_spots = {100, 200}, .maturity = 1, .payment_time = 1.5,
               .strike = 1, .notional = 100});
    auto deterministic = price(market, std::vector{r, r}, 1025, 77, 1);
    const double expected = 100 * (std::exp(.05) - 1) * std::exp(-.05 * 1.5);
    assert(std::abs(deterministic[0].mean - expected) < 1e-10);
    assert(deterministic[1].difference == 0 && deterministic[1].difference_std_error == 0);
    market.volatilities = {.2, .3};
    auto a = price(market, std::vector{r, r}, 4097, 77, 1);
    auto b = price(market, std::vector{r, r}, 4097, 77, 4);
    assert(a[0].mean == b[0].mean && a[0].std_error == b[0].std_error);
    assert(a[1].difference == 0 && a[1].difference_std_error == 0);
    assert(a[0].std_error > 0);

    Market single{.spots = {100}, .volatilities = {.2}, .dividend_yields = {0},
                  .correlation = {{1}}, .rate = .05};
    Rainbow vanilla({.reference_spots = {100}, .maturity = 1, .payment_time = 1,
                     .strike = 1, .notional = 100});
    auto quote = price(single, std::vector{vanilla}, 100000, 19, 2);
    // Black-Scholes call price for S=K=100, r=5%, sigma=20%, T=1.
    assert(std::abs(quote[0].mean - 10.4505835721856) < 5 * quote[0].std_error);
    bool bad_market = false;
    single.correlation[0][0] = std::numeric_limits<double>::quiet_NaN();
    try { (void)price(single, std::vector{vanilla}, 10); }
    catch (const std::invalid_argument&) { bad_market = true; }
    assert(bad_market);

    Market fixed{.spots = {1}, .volatilities = {0}, .dividend_yields = {0},
                 .correlation = {{1}}, .rate = 0};
    SequenceProduct first{{1}, {{{1, 2}}}};
    SequenceProduct second{{.5, 1}, {{{1, 2}}, {{2, 4}}}};
    auto mixed = price(fixed, std::vector{first, second}, 2);
    assert(mixed[0].mean == 1.5 && mixed[0].std_error == .5);
    assert(mixed[1].mean == 4.5 && mixed[1].std_error == 1.5);
    assert(mixed[1].difference == 3 && mixed[1].difference_std_error == 1);

    SequenceProduct large{{1}, {{{1e200, 2e200}}}};
    auto large_quote = price(fixed, std::vector{large}, 2);
    assert(std::abs(large_quote[0].mean / 1e200 - 1.5) < 1e-12);
    assert(std::abs(large_quote[0].std_error / 1e200 - .5) < 1e-12);

    SequenceProduct positive{{1}, {{{1e308, 1e308}}}};
    SequenceProduct negative{{1}, {{{-1e308, -1e308}}}};
    bool difference_overflow = false;
    try { (void)price(fixed, std::vector{positive, negative}, 2); }
    catch (const std::overflow_error&) { difference_overflow = true; }
    assert(difference_overflow);

    // Paired central spot delta: analytic Black-Scholes value and sampled error.
    Market risk_market{.spots = {100}, .volatilities = {.2}, .dividend_yields = {0},
                       .correlation = {{1}}, .rate = .05};
    auto delta = spot_delta(risk_market, vanilla, 0, .01, 100000, 19, 2);
    assert(delta.std_error > 0);
    assert(std::abs(delta.delta - .636830651175619) < 5 * delta.std_error);
    auto delta_parallel = spot_delta(risk_market, vanilla, 0, .01, 100000, 19, 4);
    assert(delta.delta == delta_parallel.delta && delta.std_error == delta_parallel.std_error);
    risk_market.volatilities[0] = 0;
    auto fixed_delta = spot_delta(risk_market, vanilla, 0, .01, 1025, 19, 1);
    assert(std::abs(fixed_delta.delta - 1) < 1e-12 && fixed_delta.std_error < 1e-12);

    PhoenixTerms risk_terms{.reference_spots = {100}, .observation_times = {1, 2},
        .payment_times = {1, 2}, .coupon_barriers = {2, 2}, .coupon_rates = {.1, .1},
        .autocall_barriers = {0, 0}, .notional = 100, .downside_barrier = 2, .memory = true};
    risk_market.rate = 0;
    auto phoenix_delta = spot_delta(risk_market, Phoenix(risk_terms), 0, .01, 1025);
    assert(std::abs(phoenix_delta.delta - 1) < 1e-12 && phoenix_delta.std_error < 1e-12);
    for (double invalid : {0., -0.01, 1., std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN(), 1e-20}) {
        bool rejected = false;
        try { (void)spot_delta(risk_market, vanilla, 0, invalid, 2); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    bool bad_asset = false;
    try { (void)spot_delta(risk_market, vanilla, 1, .01, 2); }
    catch (const std::invalid_argument&) { bad_asset = true; }
    assert(bad_asset);

}
