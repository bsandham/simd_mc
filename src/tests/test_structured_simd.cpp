#include <simd_mc/simd_mc.hpp>
#include <simd_mc/core/block_termination.hpp>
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

// Feed basis vectors into the path transform. Standardised increments must
// have unit covariance, including irregular grids and odd interval counts.
static void check_plan(std::vector<double> times, simd::PathConstruction method) {
    simd::detail_simd::PathPlan plan(times, method);
    const auto n = times.size();
    std::vector<simd::detail_simd::Shocks> shocks(n);
    std::vector<double> cov(n*n);
    for (std::size_t i = 0; i < n; ++i) {
        plan.generate(shocks, [&](std::size_t j) {
            auto z = simd::FloatV(float(i == j));
            return std::pair{z, -z};
        });
        for (std::size_t j = 0; j < n; ++j) {
            assert(shocks[j][0][0] == -shocks[j][1][0]);
            for (std::size_t k = 0; k < n; ++k)
                cov[j*n+k] += shocks[j][0][0] * shocks[k][0][0];
        }
    }
    for (std::size_t j = 0; j < n*n; ++j)
        assert(std::abs(cov[j] - double(j/n == j%n)) < 1e-5);
}

int main() {
    check_plan({0.1, 0.3, 0.45, 0.5, 2.}, simd::PathConstruction::BrownianBridge);
    // Empty and sparse masks include no obligations from invalid tail lanes.
    using simd_mc::MaskV;
    MaskV valid(false), done(false);
    assert(simd_mc::BlockTermination<MaskV>(valid).finished(done));
    valid[0] = true;
    assert(!simd_mc::BlockTermination<MaskV>(valid).finished(done));
    done[0] = true;
    assert(simd_mc::BlockTermination<MaskV>(valid).finished(done));
    if (simd_mc::FloatV::size() > 1) {
        valid[simd_mc::FloatV::size() - 1] = true;
        assert(!simd_mc::BlockTermination<MaskV>(valid).finished(done));
        done[simd_mc::FloatV::size() - 1] = true;
        assert(simd_mc::BlockTermination<MaskV>(valid).finished(done));
    }

    simd_mc::BlockQuoteTermination<MaskV> no_quotes(0);
    no_quotes.reset(valid);
    assert(no_quotes.all_finished());
    simd_mc::BlockQuoteTermination<MaskV> tracker(2);
    tracker.reset(valid);
    tracker.retire(0, MaskV(false));
    assert(!tracker.finished(0) && !tracker.all_finished());
    tracker.retire(0, done);
    tracker.retire(0, done); // retirement is idempotent
    assert(tracker.finished(0) && !tracker.all_finished());
    tracker.retire(1, done);
    assert(tracker.finished(1) && tracker.all_finished());
    tracker.reset(valid);
    assert(!tracker.finished(0) && !tracker.finished(1) && !tracker.all_finished());
    tracker.reset(MaskV(false));
    assert(tracker.all_finished() && tracker.finished(0) && tracker.finished(1));
    tracker.retire(0, MaskV(false));
    tracker.retire(1, MaskV(false));
    assert(tracker.all_finished());

    // ---- zero-volatility deterministic cashflows ---------------------------
    Market flat{{100, 100}, {0, 0}, {0, 0}, {{1, 0}, {0, 1}}, 0.05};

    // Phoenix: spot at t=0.25 is 100*exp(0.05*0.25) > 100, so it autocalls at
    // the first observation. Payoff (100 + 100*2%) discounted to 0.25.
    auto ph = simd::price_phoenix(flat, std::vector{phoenix_terms({1.0, 1.0, 1.0, 1.0})}, 4097, 42);
    const double ph_expected = (100.0 + 2.0) * std::exp(-0.05 * 0.25);
    assert(std::abs(ph[0].mean - ph_expected) < 1e-3);
    assert(ph[0].std_error == 0.0);
    const auto ph_small = simd::price_phoenix(flat, std::vector{phoenix_terms({1, 1, 1, 1})}, 2, 123, 1);
    assert(ph_small[0].mean == ph[0].mean);
    assert(ph_small[0].std_error == 0.0);


    // Quotes finish at different observations. Paid coupons must survive both
    // per-quote skipping and the block exit after the final call. Include a
    // partial block and multiple independent 256-path RNG groups.
    auto first_call = phoenix_terms({0.9, 0.9, 0.9, 0.9});
    auto second_call = phoenix_terms({0, 0.9, 0.9, 0.9});
    auto never_call = phoenix_terms({0, 0, 0, 0});
    Market almost_flat = flat;
    almost_flat.volatilities = {1e-8, 1e-8};
    for (std::size_t count : {std::size_t(2), simd::W + 1, std::size_t(513)}) {
        auto mixed = simd::price_phoenix(almost_flat, {first_call, second_call, never_call}, count, 42, 1);
        const double second_expected = 2 * std::exp(-0.05 * 0.25) + 102 * std::exp(-0.05 * 0.5);
        const double maturity_expected = 2 * std::exp(-0.05 * 0.25) + 2 * std::exp(-0.05 * 0.5) +
                                         2 * std::exp(-0.05 * 0.75) + 102 * std::exp(-0.05);
        assert(std::abs(mixed[0].mean - ph_expected) < 1e-3);
        assert(std::abs(mixed[1].mean - second_expected) < 1e-3);
        assert(std::abs(mixed[2].mean - maturity_expected) < 1e-3);
        for (const auto& quote : mixed) assert(quote.std_error == 0.0);
        auto early = simd::price_phoenix(almost_flat, {first_call, second_call}, count, 42, 1);
        assert(early[0].mean == mixed[0].mean && early[1].mean == mixed[1].mean);
        assert(early[1].difference == mixed[1].difference);
        assert(early[1].difference_std_error == mixed[1].difference_std_error);
    }

    // An extended early call fixes both its coupon and premium at observation,
    // even though payment is deferred and a different quote remains live.
    auto deferred_call = first_call;
    auto deferred_live = never_call;
    deferred_call.payment_times = deferred_live.payment_times = {0.4, 0.6, 0.9, 1.2};
    deferred_call.autocall_premium_rates = {0.05, 0.05, 0.05, 0.05};
    auto deferred = simd::price_phoenix(almost_flat, {deferred_call, deferred_live}, 513, 42, 2);
    auto deferred_single = simd::price_phoenix(almost_flat, {deferred_call}, 513, 42, 1);
    const double deferred_expected = 107 * std::exp(-0.05 * 0.4);
    const double deferred_live_expected = 2 * std::exp(-0.05 * 0.4) +
        2 * std::exp(-0.05 * 0.6) + 2 * std::exp(-0.05 * 0.9) +
        102 * std::exp(-0.05 * 1.2);
    assert(std::abs(deferred[0].mean - deferred_expected) < 1e-3);
    assert(std::abs(deferred[1].mean - deferred_live_expected) < 1e-3);
    assert(deferred[0].mean == deferred_single[0].mean);
    assert(deferred[0].std_error == 0.0 && deferred[1].std_error == 0.0);

    // A still-live quote must retain its exact seeded stream and paired
    // statistics when another quote finishes early in only some paths.
    Market random_market{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
    const RainbowTerms best{.reference_spots = {100,100}, .maturity = 1, .payment_time = 1,
                            .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    auto bridge = simd::price_phoenix_net(random_market, {phoenix_terms({1, 1, 1, 1})}, 8192, 54, 2,
        sobol::Scramble::DigitalShift, simd::PathConstruction::BrownianBridge);
    assert(std::abs(bridge[0].mean - 101.47) < 0.3);
    for (auto mode : {sobol::Scramble::DigitalShift, sobol::Scramble::LinearMatrixShift}) {
        const auto r = simd::price_rainbow_net(random_market, {best}, 8192, 71, 1, mode);
        assert(std::abs(r.front().mean - 15.51853) < 0.05);
        assert(r.front().mean == simd::price_rainbow_net(random_market, {best}, 8192, 71, 3, mode)[0].mean);
        auto a = simd::price_phoenix_net(random_market, {first_call, never_call}, 1024, 71, 1, mode);
        auto b = simd::price_phoenix_net(random_market, {never_call}, 1024, 71, 2, mode);
        assert(a[1].mean == b[0].mean);
        assert(a[1].mean != simd::price_phoenix_net(random_market, {never_call}, 1024, 72, 1, mode)[0].mean);
    }
    {
        std::vector<double> estimates;
        const auto replicated = simd::replicate(2, 41, [&](std::uint64_t seed) {
            auto sheet = simd::price_rainbow_net(random_market, {best, best}, 1024, seed, 1);
            estimates.push_back(sheet[0].mean);
            return sheet;
        });
        assert(estimates.size() == 2 && estimates[0] != estimates[1]);
        assert(replicated[0].mean == (estimates[0] + estimates[1]) / 2);
        assert(std::abs(replicated[0].std_error - std::abs(estimates[0]-estimates[1])/2) < 1e-12);
        assert(replicated[1].difference_std_error == 0);
        assert(replicated[1].engine == EngineUsed::Simd);
    }
    {
        // Replicate callbacks may mutate state, nest or price a different
        // schedule. Preparing future LMS nets must preserve those semantics.
        using Mode = sobol::Scramble;
        auto terms = phoenix_terms({1, 1, 1, 1});
        constexpr int dates = 64;
        terms.observation_times.clear();
        for (int j = 1; j <= dates; ++j) terms.observation_times.push_back(double(j) / dates);
        terms.payment_times = terms.observation_times;
        terms.coupon_barriers.assign(dates, 0.7);
        terms.coupon_rates.assign(dates, 0.001);
        terms.autocall_barriers.assign(dates, 1.);
        std::vector<std::uint64_t> seen;
        auto price = [&](std::uint64_t seed, int workers) {
            return simd::price_phoenix_net(random_market, {terms}, 256, seed, workers,
                                           Mode::LinearMatrixShift);
        };
        auto serial = simd::replicate(11, 73, [&](std::uint64_t seed) {
            seen.push_back(seed);
            return price(seed, 1);
        });
        std::size_t next = 0;
        auto batch = simd::replicate(11, 73, [&](std::uint64_t seed) {
            assert(seed == seen.at(next++));
            auto sheet = price(seed, 4);
            auto nested = simd::replicate(2, seed, [&](std::uint64_t inner) {
                return simd::price_rainbow_net(random_market, {best}, 256, inner, 1);
            });
            assert(nested.size() == 1);
            assert(sheet[0].mean == price(seed, 1)[0].mean);
            return sheet;
        });
        assert(next == 11 && serial[0].mean == batch[0].mean);
        assert(serial[0].std_error == batch[0].std_error);

        // A callback may skip LMS for some seeds. The short final block
        // must never consume an unused net from the previous block.
        std::size_t call = 0;
        auto mixed = simd::replicate(11, 73, [&](std::uint64_t seed) {
            ++call;
            return price(seed, call == 1 || call == 10 ? 4 : 1);
        });
        assert(mixed[0].mean == serial[0].mean);
    }
    try {
        simd::price_rainbow_net(random_market, {best}, 1025);
        assert(false);
    } catch (const std::invalid_argument&) {}
    for (std::size_t count : {simd::W + 1, std::size_t(1027)}) {
        auto mixed = simd::price_phoenix(random_market, {first_call, never_call, never_call}, count, 71, 1);
        auto parallel = simd::price_phoenix(random_market, {first_call, never_call, never_call}, count, 71, 4);
        auto reference = simd::price_phoenix(random_market, {never_call}, count, 71, 1);
        assert(mixed[1].mean == reference[0].mean);
        assert(mixed[1].std_error == reference[0].std_error);
        assert(mixed[2].mean == mixed[1].mean);
        assert(mixed[2].difference == mixed[1].difference);
        assert(mixed[2].difference_std_error == mixed[1].difference_std_error);
        for (std::size_t q = 0; q < mixed.size(); ++q) {
            assert(mixed[q].mean == parallel[q].mean);
            assert(mixed[q].std_error == parallel[q].std_error);
            assert(mixed[q].difference == parallel[q].difference);
            assert(mixed[q].difference_std_error == parallel[q].difference_std_error);
        }
    }

    // Once every quote has called, later unstable evolution must not be
    // evaluated. The same paths must still be checked when a quote is live.
    Market volatile_market{{100, 100}, {30, 30}, {0, 0}, {{1, 0}, {0, 1}}, 0};
    auto early_terms = phoenix_terms({1e-20, 1e-20, 1e-20, 1e-20});
    early_terms.observation_times = {0.001, 0.5, 0.75, 1};
    early_terms.payment_times = early_terms.observation_times;
    auto live_terms = early_terms;
    live_terms.autocall_barriers.assign(4, 0);
    auto completed = simd::price_phoenix(volatile_market, {early_terms}, simd::W + 1, 42, 1);
    assert(completed.size() == 1 && completed[0].mean > 0);
    bool live_range_error = false;
    try { (void)simd::price_phoenix(volatile_market, {early_terms, live_terms}, simd::W + 1, 42, 1); }
    catch (const std::overflow_error&) { live_range_error = true; }
    assert(live_range_error);

    // A downside payment of at most half the smallest normal float must
    // trigger the range error before fast-math can flush the principal to zero.
    {
        Market half{{50, 100}, {0, .2}, {0, 0}, {{1, 0}, {0, 1}}, 0};
        auto tiny = phoenix_terms({0, 0, 0, 0});
        tiny.notional = std::numeric_limits<float>::min();
        tiny.coupon_rates.assign(4, 0);
        try {
            (void)simd::price_phoenix(half, {tiny}, simd::W + 1, 42, 1);
            assert(false);
        } catch (const std::overflow_error&) {}
        tiny.downside_barrier = 0;
        assert(simd::price_phoenix(half, {tiny}, simd::W + 1, 42, 1)[0].mean == tiny.notional);
    }

    // Rainbow: best-of call, zero vol -> spot 100*exp(0.05) at maturity.
    RainbowTerms rt{.reference_spots = {100, 100}, .maturity = 1, .payment_time = 1,
                    .strike = 1, .notional = 100, .best_of = true, .is_call = true};
    auto rb = simd::price_rainbow(flat, std::vector{rt}, 4097, 42);
    const double rb_expected = 100.0 * (1.0 - std::exp(-0.05));
    assert(std::abs(rb[0].mean - rb_expected) < 1e-3);
    assert(rb[0].std_error == 0.0);

    // A deterministic leg just below a threshold must retain its double
    // comparison even when the other asset is simulated in packed lanes.
    for (int fixed = 0; fixed < 2; ++fixed) {
        Market mixed{{100, 10000}, {0, .01}, {0, 0}, {{1, 0}, {0, 1}}, 0};
        if (fixed == 1) {
            mixed.spots = {10000, 100};
            mixed.volatilities = {.01, 0};
        }
        auto terms = phoenix_terms({0, 0, 0, 0});
        terms.coupon_barriers.assign(4, 1.0 + 1e-9);
        terms.downside_barrier = 1.0 + 1e-9;
        auto result = simd::price_phoenix(mixed, std::vector{terms}, 4097, 42, 2);
        assert(std::abs(result[0].mean - 100.0) < 0.001);
        assert(result[0].std_error == 0.0);
    }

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
    auto scalar_quote = scalar::price(m, scalar_products, 100000, 42, 1);
    auto simd_quote = simd::price_phoenix(m, simd_terms, 100000, 42);
    for (int i = 0; i < 8; ++i) {
        const double combined = std::sqrt(scalar_quote[i].std_error * scalar_quote[i].std_error +
                                          simd_quote[i].std_error * simd_quote[i].std_error);
        assert(std::abs(scalar_quote[i].mean - simd_quote[i].mean) < 5.0 * combined);
    }

    // Every survivor mask must pack all numeric sidecars in the same order.
    for (unsigned bits = 0; bits < (1u << simd::W); ++bits) {
        simd::MaskV mask(false);
        for (std::size_t lane = 0; lane < simd::W; ++lane) mask[lane] = (bits & (1u << lane)) != 0;
        simd::detail_simd::SurvivorPack pack(mask);
        simd::FloatV first([](auto i) { return float(i + 1); });
        simd::FloatV second = first * simd::FloatV(10);
        float a[simd::W]{}, b[simd::W]{};
        pack.store(first, a); pack.store(second, b);
        std::size_t out = 0;
        for (std::size_t lane = 0; lane < simd::W; ++lane) if (bits & (1u << lane)) {
            assert(a[out] == float(lane+1));
            assert(b[out] == float(10*(lane+1)));
            ++out;
        }
        assert(out == pack.count);
    }

    // Compact paths refill blocks between dates, while all quotes
    // still share each path and worker count must not change the result.
    auto compact_terms = simd_terms;
    compact_terms.push_back(compact_terms.front());
    auto compact = simd::price_phoenix_compact(m, compact_terms, 100003, 42, 1);
    auto compact_parallel = simd::price_phoenix_compact(m, compact_terms, 100003, 42, 4);
    for (std::size_t i = 0; i < compact_terms.size(); ++i) {
        const auto& reference = scalar_quote[i % simd_terms.size()];
        const double combined = std::hypot(reference.std_error, compact[i].std_error);
        assert(std::abs(reference.mean - compact[i].mean) < 5 * combined);
        assert(compact[i].mean == compact_parallel[i].mean);
        assert(compact[i].std_error == compact_parallel[i].std_error);
        assert(compact[i].difference == compact_parallel[i].difference);
        assert(compact[i].difference_std_error == compact_parallel[i].difference_std_error);
    }
    assert(compact.back().difference == 0.0);
    assert(compact.back().difference_std_error == 0.0);

    // Late autocall pays the previously missed memory coupon at its payment date.
    Market near_flat{{100, 100}, {1e-6, 1e-6}, {0, 0}, {{1, 0}, {0, 1}}, 0};
    auto memory_terms = phoenix_terms({2, 2, .5, 0});
    memory_terms.coupon_barriers = {2, .5, .5, .5};
    auto no_coupon = memory_terms;
    no_coupon.memory = false;
    no_coupon.coupon_rates.assign(4, 0);
    for (std::size_t count : {std::size_t(2), simd::W, simd::W+1, std::size_t(255), std::size_t(256), std::size_t(257)}) {
        auto c = simd::price_phoenix_compact(near_flat, {memory_terms, no_coupon}, count, 42, 1);
        auto p = simd::price_phoenix_compact(near_flat, {memory_terms, no_coupon}, count, 42, 4);
        assert(std::abs(c[0].mean - 106) < 1e-4);
        assert(std::abs(c[1].mean - 100) < 1e-4);
        assert(std::abs(c[1].difference + 6) < 1e-4);
        assert(c[0].mean == p[0].mean && c[0].std_error == p[0].std_error);
        assert(c[1].difference == p[1].difference && c[1].difference_std_error == p[1].difference_std_error);
    }
    // Premium is paid with the memory coupon when the note calls; buffered
    // principal is paid only when it survives to maturity.
    auto premium = memory_terms;
    premium.autocall_premium_rates = {0.01, 0.02, 0.10, 0.20};
    premium.downside_barrier = 0;
    premium.maturity_buffer = BufferedPrincipal{.buffer = 0.1, .participation = 2};
    auto buffered = premium;
    buffered.autocall_barriers.assign(4, 0);
    buffered.coupon_rates.assign(4, 0);
    Market depressed = near_flat;
    depressed.spots = {70, 80};
    auto premium_result = simd::price_phoenix_compact(near_flat, {premium}, 257, 42, 2);
    assert(std::abs(premium_result[0].mean - 116) < 1e-3);
    auto buffered_result = simd::price_phoenix_compact(depressed, {buffered}, 257, 42, 2);
    assert(std::abs(buffered_result[0].mean - 60) < 1e-3);
    auto fixed_buffered = simd::price_phoenix(depressed, {buffered}, 257, 42, 2);
    assert(std::abs(fixed_buffered[0].mean - 60) < 1e-3);
    auto fixed_premium = simd::price_phoenix(near_flat, {premium}, 257, 42, 2);
    assert(std::abs(fixed_premium[0].mean - 116) < 1e-3);

    // The deterministic leg remains the bottleneck in mixed-volatility mode.
    Market mixed_buffer_market{{70, 200}, {0, .01}, {0, 0}, {{1, 0}, {0, 1}}, 0};
    auto mixed_buffer = simd::price_phoenix(mixed_buffer_market, {buffered}, 257, 42, 2);
    assert(std::abs(mixed_buffer[0].mean - 60) < 1e-3);
    assert(mixed_buffer[0].std_error == 0);
    auto clamped = buffered;
    clamped.maturity_buffer->participation = 10;
    assert(simd::price_phoenix_compact(depressed, {clamped}, 257)[0].mean == 0);

    auto stochastic_premium = premium;
    stochastic_premium.autocall_barriers = {1.05, 1.05, 1.05, 1.05};
    auto stochastic_buffer = stochastic_premium;
    stochastic_buffer.autocall_barriers.assign(4, 0);
    const std::vector<PhoenixTerms> extended{stochastic_premium, stochastic_buffer, stochastic_premium,
                                              phoenix_terms({1.05, 1.05, 1.05, 1.05})};
    std::vector<Phoenix> extended_scalar;
    for (const auto& t : extended) extended_scalar.emplace_back(t);
    const auto scalar_extended = scalar::price(m, extended_scalar, 100003, 42, 1);
    const auto compact_extended = simd::price_phoenix_compact(m, extended, 100003, 42, 1);
    const auto compact_extended_parallel = simd::price_phoenix_compact(m, extended, 100003, 42, 4);
    const auto fixed_extended = simd::price_phoenix(m, extended, 100003, 42, 2);
    for (std::size_t i = 0; i < extended.size(); ++i) {
        const double compact_error = std::hypot(scalar_extended[i].std_error, compact_extended[i].std_error);
        const double fixed_error = std::hypot(scalar_extended[i].std_error, fixed_extended[i].std_error);
        assert(std::abs(scalar_extended[i].mean - compact_extended[i].mean) < 5 * compact_error);
        assert(std::abs(scalar_extended[i].mean - fixed_extended[i].mean) < 5 * fixed_error);
        assert(compact_extended[i].mean == compact_extended_parallel[i].mean);
        assert(compact_extended[i].std_error == compact_extended_parallel[i].std_error);
        assert(compact_extended[i].difference == compact_extended_parallel[i].difference);
        assert(compact_extended[i].difference_std_error == compact_extended_parallel[i].difference_std_error);
    }
    assert(compact_extended[2].difference == 0 && compact_extended[2].difference_std_error == 0);

    // Disabled call dates do not need to represent their unused premiums.
    auto unused_premium = buffered;
    unused_premium.autocall_premium_rates.assign(4, 1e100);
    assert(std::abs(simd::price_phoenix_compact(depressed, {unused_premium}, 257)[0].mean - 60) < 1e-3);
    auto overflow_premium = premium;
    overflow_premium.autocall_premium_rates[2] = 1e100;
    bool premium_rejected = false;
    try { (void)simd::price_phoenix_compact(near_flat, {overflow_premium}, 2); }
    catch (const std::exception&) { premium_rejected = true; }
    assert(premium_rejected);

    bool mixed_rejected = false;
    auto mixed_market = near_flat; mixed_market.volatilities[0] = 0;
    try { (void)simd::price_phoenix_compact(mixed_market, {memory_terms}, 2); }
    catch (const std::invalid_argument&) { mixed_rejected = true; }
    assert(mixed_rejected);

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
            assert(parallel_rainbow[i].std_error == r[i].std_error);
            assert(parallel_rainbow[i].difference == r[i].difference);
            assert(parallel_rainbow[i].difference_std_error == r[i].difference_std_error);
            assert(parallel_phoenix[i].mean == serial_phoenix[i].mean);
            assert(parallel_phoenix[i].std_error == serial_phoenix[i].std_error);
            assert(parallel_phoenix[i].difference == serial_phoenix[i].difference);
            assert(parallel_phoenix[i].difference_std_error == serial_phoenix[i].difference_std_error);
        }
    }

    // A partial SIMD block must not contribute unused lanes to the moments.
    // Compare with an independently known constant payoff, including the paired difference.
    for (std::size_t count : {std::size_t(2), simd::W, simd::W + 1, std::size_t(256), std::size_t(257)}) {
        auto flat_quotes = simd::price_rainbow(flat, std::vector{rt, rt}, count, 42, 1);
        assert(std::abs(flat_quotes[0].mean - rb_expected) < 1e-3);
        assert(flat_quotes[0].std_error == 0.0);
        assert(flat_quotes[1].difference == 0.0);
        assert(flat_quotes[1].difference_std_error == 0.0);
        auto parallel = simd::price_rainbow(flat, std::vector{rt, rt}, count, 42, 2);
        assert(parallel[0].mean == flat_quotes[0].mean);
        assert(parallel[0].std_error == flat_quotes[0].std_error);
    }

    // Range validation must reject nonzero subnormals and overflow even when
    // the compiler is allowed to assume finite float values.
    using simd::detail_simd::DoubleV;
    using simd::detail_simd::invalid_range;
    const auto all = typename DoubleV::mask_type(true);
    assert(!invalid_range(DoubleV(0.0), all));
    assert(invalid_range(DoubleV(std::numeric_limits<double>::infinity()), all));
    assert(!invalid_range(DoubleV(std::numeric_limits<float>::min()), all));
    assert(invalid_range(DoubleV(double(std::numeric_limits<float>::min()) / 2), all));
    assert(invalid_range(DoubleV(-double(std::numeric_limits<float>::min()) / 2), all));
    assert(invalid_range(DoubleV(double(std::numeric_limits<float>::max()) * 2), all));
    assert(!invalid_range(DoubleV(double(std::numeric_limits<float>::max()) * 2), typename DoubleV::mask_type(false)));

    // Both the original and discounted cashflow must fit, including when only
    // one of them is out of range. Inactive lanes must never trigger rejection.
    using simd::detail_simd::invalid_flow;
    constexpr double lo = std::numeric_limits<float>::min();
    constexpr double hi = std::numeric_limits<float>::max();
    for (double amount : {0.0, lo / 2, lo, 1.0, hi, hi * 2}) {
        for (float factor : {0.5f, 1.0f, 2.0f}) {
            const auto fits = [](double x) { return x == 0 || (x >= lo && x <= hi); };
            assert(invalid_flow(DoubleV(amount), factor, all) ==
                   (!fits(amount) || !fits(amount * factor)));
        }
    }
    for (std::size_t lane = 0; lane < simd::W; ++lane) {
        MaskV selected(false);
        selected[lane] = true;
        DoubleV amounts(1.0);
        amounts[lane] = hi;
        assert(invalid_flow(amounts, 2.0f, simd::detail_simd::widen_mask(selected)));
        assert(!invalid_flow(amounts, 2.0f, simd::detail_simd::widen_mask(!selected)));
    }

    // Distinct lane sequences merged after a partial block must give the same
    // mean and variance as an independent scalar long-double calculation.
    simd::detail_simd::VectorMoments moments;
    simd::detail_simd::Moments expected;
    for (std::size_t block = 0; block < 3; ++block) {
        const std::size_t lanes = block == 2 ? 2 : simd::W;
        DoubleV x([&](auto lane) { return 100000.0 + 3.0 * block + double(lane); });
        moments.add(x, double(block + 1), simd::detail_simd::widen_mask(simd::detail_simd::live_lanes(lanes)));
        for (std::size_t lane = 0; lane < lanes; ++lane) expected.add(100000.0L + 3.0L * block + lane);
    }
    simd::detail_simd::Moments actual;
    moments.merge_into(actual, 3, 2);
    assert(actual.n == expected.n);
    assert(std::abs(actual.mean - expected.mean) < 1e-10L);
    assert(std::abs(actual.standard_error() - expected.standard_error()) < 1e-10);

    // A large common offset must not lose the small between-lane variance.
    // Exercise both complete and partial blocks, including inactive lanes.
    for (std::size_t tail_count : {std::size_t(0), std::size_t(1), simd::W - 1}) {
        simd::detail_simd::VectorMoments shifted;
        simd::detail_simd::Moments reference;
        for (std::size_t block = 0; block < 3; ++block) {
            const std::size_t lanes = block == 2 && tail_count ? tail_count : simd::W;
            DoubleV x([&](auto lane) { return 1073741824.0 + 128.0 * (block + std::size_t(lane)); });
            shifted.add(x, double(block + 1), simd::detail_simd::widen_mask(simd::detail_simd::live_lanes(lanes)));
            for (std::size_t lane = 0; lane < lanes; ++lane)
                reference.add(1073741824.0L + 128.0L * (block + lane));
        }
        simd::detail_simd::Moments reduced;
        shifted.merge_into(reduced, 3, tail_count);
        assert(reduced.n == reference.n);
        assert(std::abs(reduced.mean - reference.mean) < 1e-6L);
        assert(std::abs(reduced.m2 - reference.m2) < 1e-7L * reference.m2);
    }

    // ---- scope guards ------------------------------------------------------
    simd::FloatV spot0(100.0f), spot1(100.0f), zero(0.0f);
    simd::FloatV tail_shock([](auto lane) { return lane < 2 ? 0.0f : 100.0f; });
    assert(simd::detail_simd::evolve(spot0, spot1, tail_shock, zero,
        simd::detail_simd::live_lanes(2), 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f));
    assert(spot0[0] == 100.0f && spot0[1] == 100.0f);
    assert(!simd::detail_simd::evolve(spot0, spot1, tail_shock, zero,
        simd::MaskV(true), 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f));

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
