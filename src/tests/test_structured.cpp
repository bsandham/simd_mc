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

    // Premium is principal, independent of coupon and ignored on disabled dates.
    auto enhanced = t;
    enhanced.downside_barrier = 0;
    enhanced.memory = true;
    enhanced.autocall_premium_rates = {.5, .1, .2};
    enhanced.maturity_buffer = BufferedPrincipal{.buffer = .2, .participation = 2};
    Phoenix premium(enhanced);
    assert(premium.observe(0, std::array{70., 200.}).amount == 0);
    cf = premium.observe(1, std::array{100., 200.});
    assert(std::abs(cf.amount - 115) < 1e-12 && cf.terminated);
    enhanced.autocall_barriers = {0, 0, 0};
    for (auto [spot, expected] : std::array{std::pair{80.,100.}, std::pair{70.,80.}, std::pair{30.,0.}}) {
        Phoenix buffered(enhanced);
        buffered.observe(0, std::array{70., 200.});
        buffered.observe(1, std::array{70., 200.});
        auto result = buffered.observe(2, std::array{spot, 200.});
        // Subtract the independently due coupon to check principal.
        const double coupon = spot >= 80 ? 9 : 0;
        assert(std::abs(result.amount - expected - coupon) < 1e-12 && result.terminated);
    }
    enhanced.autocall_barriers[2] = .5;
    Phoenix final_call(enhanced);
    final_call.observe(0, std::array{70., 200.});
    final_call.observe(1, std::array{70., 200.});
    cf = final_call.observe(2, std::array{70., 200.});
    assert(std::abs(cf.amount - 120) < 1e-12 && cf.terminated);
    auto rejects = [](const PhoenixTerms& terms) {
        try { Phoenix ignored(terms); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto invalid = enhanced; invalid.autocall_premium_rates = {.1}; assert(rejects(invalid));
    for (double x : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        invalid = enhanced; invalid.autocall_premium_rates[0] = x; assert(rejects(invalid));
        invalid = enhanced; invalid.maturity_buffer->buffer = x; assert(rejects(invalid));
        invalid = enhanced; invalid.maturity_buffer->participation = x; assert(rejects(invalid));
    }
    invalid = enhanced; invalid.maturity_buffer->buffer = 1.01; assert(rejects(invalid));
    invalid = enhanced; invalid.maturity_buffer->participation = 0; assert(rejects(invalid));
    invalid = enhanced; invalid.downside_barrier = .5; assert(rejects(invalid));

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
    auto deterministic = scalar::price(market, std::vector{r, r}, 1025, 77, 1);
    const double expected = 100 * (std::exp(.05) - 1) * std::exp(-.05 * 1.5);
    assert(std::abs(deterministic[0].mean - expected) < 1e-10);
    assert(deterministic[0].engine == EngineUsed::Scalar);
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
    assert(quote[0].engine == EngineUsed::Scalar); // single asset: no SIMD engine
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

    // SIMD paired bumps keep references contractual and share paths.
    Market simd_market{.spots = {100, 200}, .volatilities = {.2, .2},
        .dividend_yields = {0, 0}, .correlation = {{1, 1}, {1, 1}}, .rate = .05};
    RainbowTerms simd_terms{.reference_spots = {100, 2000}, .maturity = 1,
        .payment_time = 1, .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    auto automatic_quote = price(simd_market, std::vector{Rainbow(simd_terms)}, 1025, 19, 1).front();
    auto vector_quote = simd::price_rainbow(simd_market, std::vector{simd_terms}, 1025, 19, 1).front();
    assert(automatic_quote.mean == vector_quote.mean && automatic_quote.std_error == vector_quote.std_error);
    assert(automatic_quote.engine == EngineUsed::Simd && vector_quote.engine == EngineUsed::Simd);
    auto typed_quote = price<Rainbow>(simd_market, std::vector{Rainbow(simd_terms)}, 1025, 19, 1).front();
    assert(typed_quote.mean == vector_quote.mean && typed_quote.std_error == vector_quote.std_error);
    assert(typed_quote.engine == EngineUsed::Simd);
    auto large_terms = simd_terms;
    large_terms.notional = 1e100;
    auto large_auto = price(simd_market, std::vector{Rainbow(large_terms)}, 257, 19, 1).front();
    auto large_scalar = scalar::price(simd_market, std::vector{Rainbow(large_terms)}, 257, 19, 1).front();
    assert(large_auto.mean == large_scalar.mean && large_auto.std_error == large_scalar.std_error);
    // The SIMD engine throws a range error on the huge notional, so the
    // dispatch falls back to scalar — and the quote must say so.
    assert(large_auto.engine == EngineUsed::Scalar && large_scalar.engine == EngineUsed::Scalar);
    bool range_rejected = false;
    try { (void)simd::price_rainbow(simd_market, std::vector{large_terms}, 257, 19, 1); }
    catch (const std::invalid_argument&) { range_rejected = true; }
    assert(range_rejected);
    auto other_terms = simd_terms; other_terms.maturity = 2; other_terms.payment_time = 2;
    std::vector<Rainbow> differing{Rainbow(simd_terms), Rainbow(other_terms)};
    auto union_auto = price(simd_market, differing, 257, 19, 1);
    auto union_scalar = scalar::price(simd_market, differing, 257, 19, 1);
    assert(union_auto[1].difference == union_scalar[1].difference);
    auto tiny_auto = spot_delta(simd_market, Rainbow(simd_terms), 0, 1e-10, 257, 19, 1);
    auto tiny_scalar = scalar::spot_delta(simd_market, Rainbow(simd_terms), 0, 1e-10, 257, 19, 1);
    assert(tiny_auto.delta == tiny_scalar.delta && tiny_auto.std_error == tiny_scalar.std_error);
    auto invalid_market = simd_market; invalid_market.correlation[0][1] = 2;
    bool invalid_rejected = false;
    try { (void)price(invalid_market, std::vector{Rainbow(simd_terms)}, 257, 19, 1); }
    catch (const std::invalid_argument&) { invalid_rejected = true; }
    assert(invalid_rejected);
    auto sd = simd::spot_delta(simd_market, simd_terms, 0, .01, 100000, 19, 1);
    auto auto_delta = spot_delta(simd_market, Rainbow(simd_terms), 0, .01, 100000, 19, 1);
    assert(auto_delta.delta == sd.delta && auto_delta.std_error == sd.std_error);
    auto typed_delta = spot_delta<Rainbow>(simd_market, Rainbow(simd_terms), 0, .01, 100000, 19, 1);
    assert(typed_delta.delta == sd.delta && typed_delta.std_error == sd.std_error);
    auto sd_parallel = simd::spot_delta(simd_market, simd_terms, 0, .01, 100000, 19, 4);
    assert(sd.std_error > 0 && std::abs(sd.delta - .636830651175619) < 5 * sd.std_error);
    assert(sd.delta == sd_parallel.delta && sd.std_error == sd_parallel.std_error);
    simd_market.volatilities = {0, 0};
    auto sd_fixed = simd::spot_delta(simd_market, simd_terms, 0, .01, 1025, 19, 1);
    assert(std::abs(sd_fixed.delta - 1) < 1e-4 && sd_fixed.std_error < 1e-10);
    PhoenixTerms simd_phoenix{.reference_spots = {100, 200}, .observation_times = {1},
        .payment_times = {1}, .coupon_barriers = {2}, .coupon_rates = {0},
        .autocall_barriers = {0}, .notional = 100, .downside_barrier = 2, .memory = false};
    auto phoenix_auto_quote = price(simd_market, std::vector{Phoenix(simd_phoenix)}, 1025, 19, 1).front();
    auto phoenix_simd_quote = simd::price_phoenix(simd_market, std::vector{simd_phoenix}, 1025, 19, 1).front();
    assert(phoenix_auto_quote.mean == phoenix_simd_quote.mean && phoenix_auto_quote.std_error == phoenix_simd_quote.std_error);
    // Zero volatilities: the SIMD Phoenix path delegates to the scalar
    // engine, so both quotes report Scalar.
    assert(phoenix_auto_quote.engine == EngineUsed::Scalar && phoenix_simd_quote.engine == EngineUsed::Scalar);
    simd_market.spots[1] = 400;
    simd_market.rate = 0;
    auto pd = simd::spot_delta(simd_market, simd_phoenix, 0, .01, 1025);
    assert(std::abs(pd.delta - 1) < 1e-10 && pd.std_error < 1e-10);
    auto auto_pd = spot_delta(simd_market, Phoenix(simd_phoenix), 0, .01, 1025);
    assert(auto_pd.delta == pd.delta && auto_pd.std_error == pd.std_error);
    bool tiny_rejected = false;
    try { (void)simd::spot_delta(simd_market, simd_terms, 0, 1e-10, 2); }
    catch (const std::invalid_argument&) { tiny_rejected = true; }
    assert(tiny_rejected);
    auto extreme_terms = simd_terms;
    extreme_terms.reference_spots[0] = std::numeric_limits<double>::max();
    bool extreme_rejected = false;
    try { (void)simd::spot_delta(simd_market, extreme_terms, 0, .5, 2); }
    catch (const std::invalid_argument&) { extreme_rejected = true; }
    assert(extreme_rejected);
    simd_market.spots = {400, 100};
    auto second_asset_delta = simd::spot_delta(simd_market, simd_phoenix, 1, .01, 1025);
    assert(std::abs(second_asset_delta.delta - .5) < 1e-10);

}
