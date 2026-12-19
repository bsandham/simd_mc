/// tests/test_analytic.cpp
/// closed-form barrier prices against the Monte Carlo engine

#include <simd_mc/simd_mc.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

using namespace simd_mc;
namespace an = simd_mc::analytic;

namespace {

int pass = 0, fail = 0;

void check(const char* name, bool ok, const char* detail = "") {
    std::printf("  %-46s %s %s\n", name, ok ? "PASS" : "FAIL", detail);
    if (ok) ++pass; else ++fail;
}

/// Terminal-conditioned Monte Carlo price: continuous monitoring, so it should
/// land on the closed form. A different code path from the analytic header.
SimulationResult continuous_mc(const an::BarrierOption& o, int n_paths, int steps) {
    SimConfig config{
        .initial_spot   = static_cast<float>(o.spot),
        .n_paths        = n_paths,
        .n_steps        = steps,
        .T              = static_cast<float>(o.maturity),
        .risk_free_rate = static_cast<float>(o.rate),
    };
    models::GBM gbm{
        .risk_free_rate = static_cast<float>(o.rate),
        .dividend_yield = static_cast<float>(o.dividend),
        .volatility     = static_cast<float>(o.volatility),
    };
    return price(gbm,
                 barriers::DownAndOutBridge{.level = static_cast<float>(o.barrier),
                                            .vol = static_cast<float>(o.volatility)},
                 payoffs::Call{.strike = static_cast<float>(o.strike)},
                 config);
}

/// The up-and-out mirror of continuous_mc().
SimulationResult continuous_mc_up(const an::BarrierOption& o, int n_paths, int steps) {
    SimConfig config{
        .initial_spot   = static_cast<float>(o.spot),
        .n_paths        = n_paths,
        .n_steps        = steps,
        .T              = static_cast<float>(o.maturity),
        .risk_free_rate = static_cast<float>(o.rate),
    };
    models::GBM gbm{
        .risk_free_rate = static_cast<float>(o.rate),
        .dividend_yield = static_cast<float>(o.dividend),
        .volatility     = static_cast<float>(o.volatility),
    };
    return price(gbm,
                 barriers::UpAndOutBridge{.level = static_cast<float>(o.barrier),
                                          .vol = static_cast<float>(o.volatility)},
                 payoffs::Call{.strike = static_cast<float>(o.strike)},
                 config);
}

/// Hard discrete checks, the price the BGK approximation is aiming at.
SimulationResult discrete_mc(const an::BarrierOption& o, int n_paths, int steps) {
    SimConfig config{
        .initial_spot   = static_cast<float>(o.spot),
        .n_paths        = n_paths,
        .n_steps        = steps,
        .T              = static_cast<float>(o.maturity),
        .risk_free_rate = static_cast<float>(o.rate),
    };
    models::GBM gbm{
        .risk_free_rate = static_cast<float>(o.rate),
        .dividend_yield = static_cast<float>(o.dividend),
        .volatility     = static_cast<float>(o.volatility),
    };
    return price(gbm,
                 barriers::DownAndOut{.level = static_cast<float>(o.barrier)},
                 payoffs::Call{.strike = static_cast<float>(o.strike)},
                 config);
}

/// The closed form against the engine, in units of the engine's own noise.
void check_against_engine(const char* name, const an::BarrierOption& o) {
    const auto mc = continuous_mc(o, 200'000, 252);
    const double analytic = an::down_and_out_call(o);
    const double sigma = (analytic - mc.price) / mc.std_error;
    char detail[96];
    std::snprintf(detail, sizeof detail, "analytic=%.4f MC=%.4f (%+.2f se)",
                  analytic, mc.price, sigma);
    check(name, std::fabs(sigma) < 4.0, detail);
}

void check_up_against_engine(const char* name, const an::BarrierOption& o) {
    const auto mc = continuous_mc_up(o, 200'000, 252);
    const double analytic = an::up_and_out_call(o);
    const double sigma = (analytic - mc.price) / mc.std_error;
    char detail[96];
    std::snprintf(detail, sizeof detail, "analytic=%.4f MC=%.4f (%+.2f se)",
                  analytic, mc.price, sigma);
    check(name, std::fabs(sigma) < 4.0, detail);
}

} // namespace

int main() {
    std::printf("Test: closed-form down-and-out call\n");

    // Barrier below the strike, with and without a dividend yield.
    check_against_engine("H=80, K=100, no dividend",
        {.spot = 100, .strike = 100, .barrier = 80, .rate = 0.05, .dividend = 0.0,
         .volatility = 0.2, .maturity = 1.0});
    check_against_engine("H=80, K=100, q=3%",
        {.spot = 100, .strike = 100, .barrier = 80, .rate = 0.05, .dividend = 0.03,
         .volatility = 0.2, .maturity = 1.0});
    // Barrier above the strike: the truncation term has to be right here.
    check_against_engine("H=95 above K=90",
        {.spot = 100, .strike = 90, .barrier = 95, .rate = 0.05, .dividend = 0.0,
         .volatility = 0.2, .maturity = 1.0});
    check_against_engine("near barrier, short maturity",
        {.spot = 100, .strike = 100, .barrier = 99, .rate = 0.05, .dividend = 0.0,
         .volatility = 0.4, .maturity = 0.25});

    std::printf("Test: closed-form up-and-out call\n");
    check_up_against_engine("H=120, K=100, no dividend",
        {.spot = 100, .strike = 100, .barrier = 120, .rate = 0.05, .dividend = 0.0,
         .volatility = 0.2, .maturity = 1.0});
    check_up_against_engine("H=110, K=90, q=3%",
        {.spot = 100, .strike = 90, .barrier = 110, .rate = 0.05, .dividend = 0.03,
         .volatility = 0.2, .maturity = 1.0});
    check_up_against_engine("H=130, K=80, long maturity",
        {.spot = 100, .strike = 80, .barrier = 130, .rate = 0.02, .dividend = 0.0,
         .volatility = 0.3, .maturity = 2.0});
    {
        an::BarrierOption at_spot = {.spot = 100, .strike = 90, .barrier = 100};
        check("up barrier at spot prices 0", an::up_and_out_call(at_spot) == 0.0);
        an::BarrierOption strike_at_barrier = {.spot = 100, .strike = 120, .barrier = 120};
        check("strike at up barrier prices 0",
              an::up_and_out_call(strike_at_barrier) == 0.0);
        an::BarrierOption near = {.spot = 100, .strike = 100, .barrier = 110};
        an::BarrierOption far = {.spot = 100, .strike = 100, .barrier = 130};
        check("price rises as the up barrier recedes",
              an::up_and_out_call(far) > an::up_and_out_call(near));
    }

    std::printf("Test: contract edges\n");
    {
        an::BarrierOption knocked_out = {.spot = 100, .strike = 100, .barrier = 100};
        check("barrier at spot prices 0", an::down_and_out_call(knocked_out) == 0.0);

        an::BarrierOption above = {.spot = 100, .strike = 100, .barrier = 120};
        check("barrier above spot prices 0", an::down_and_out_call(above) == 0.0);

        an::BarrierOption monotone_a = {.spot = 100, .strike = 100, .barrier = 80};
        an::BarrierOption monotone_b = {.spot = 100, .strike = 100, .barrier = 90};
        check("price falls as the barrier rises",
              an::down_and_out_call(monotone_b) < an::down_and_out_call(monotone_a));

        bool threw = false;
        try {
            an::BarrierOption bad = {.volatility = 0.0};
            (void)an::down_and_out_call(bad);
        } catch (const std::invalid_argument&) { threw = true; }
        check("zero volatility is rejected", threw);

        // Nonfinite inputs must throw even under -ffast-math, where
        // std::isfinite can be optimised away. Build them from bits so the
        // compiler cannot fold the test away either.
        const double nan = std::bit_cast<double>(0x7ff8000000000000ull);
        const double inf = std::bit_cast<double>(0x7ff0000000000000ull);
        double an::BarrierOption::* const fields[] = {
            &an::BarrierOption::spot, &an::BarrierOption::strike,
            &an::BarrierOption::barrier, &an::BarrierOption::rate,
            &an::BarrierOption::dividend, &an::BarrierOption::volatility,
            &an::BarrierOption::maturity};
        bool all_throw = true;
        for (double bad : {nan, inf, -inf}) {
            for (auto field : fields) {
                an::BarrierOption o;
                o.*field = bad;
                for (auto fn : {an::down_and_out_call, an::up_and_out_call}) {
                    bool rejected = false;
                    try { (void)fn(o); }
                    catch (const std::invalid_argument&) { rejected = true; }
                    all_throw = all_throw && rejected;
                }
            }
        }
        check("nonfinite contract fields are rejected", all_throw);
    }

    std::printf("Test: BGK shifted barrier\n");
    {
        const double down = an::bgk_shifted_barrier(90.0, 0.2, 1.0, 252, false);
        const double up   = an::bgk_shifted_barrier(90.0, 0.2, 1.0, 252, true);
        check("down barrier shifts lower", down < 90.0 && down > 89.0);
        check("up barrier shifts higher", up > 90.0 && up < 91.0);
        check("finer monitoring shifts less",
              an::bgk_shifted_barrier(90.0, 0.2, 1.0, 252, false)
                  > an::bgk_shifted_barrier(90.0, 0.2, 1.0, 16, false));

        const double nan = std::bit_cast<double>(0x7ff8000000000000ull);
        const double inf = std::bit_cast<double>(0x7ff0000000000000ull);
        bool bgk_throws = true;
        for (double bad : {nan, inf}) {
            const double args[][3] = {{bad, 0.2, 1.0}, {90.0, bad, 1.0}, {90.0, 0.2, bad}};
            for (const auto& a : args) {
                bool rejected = false;
                try { (void)an::bgk_shifted_barrier(a[0], a[1], a[2], 252, false); }
                catch (const std::invalid_argument&) { rejected = true; }
                bgk_throws = bgk_throws && rejected;
            }
        }
        check("nonfinite BGK inputs are rejected", bgk_throws);

        // The approximation exists to beat continuous monitoring on a discrete
        // contract. Near barrier with daily monitoring the discreteness effect is
        // large and BGK should all but erase it, well outside Monte Carlo noise.
        const an::BarrierOption o = {.spot = 100, .strike = 100, .barrier = 95,
                                     .rate = 0.05, .dividend = 0.0,
                                     .volatility = 0.2, .maturity = 1.0};
        const auto mc = discrete_mc(o, 400'000, 252);
        const double bgk_err = std::fabs(an::down_and_out_call_bgk(o, 252) - mc.price);
        const double cont_err = std::fabs(an::down_and_out_call(o) - mc.price);
        char detail[96];
        std::snprintf(detail, sizeof detail, "bgk err=%.4f continuous err=%.4f",
                      bgk_err, cont_err);
        check("BGK beats continuous monitoring", bgk_err < 0.2 * cont_err, detail);

        // And it degrades near the barrier on a coarse grid: do not let a future
        // refactor quietly claim otherwise.
        const an::BarrierOption near = {.spot = 100, .strike = 100, .barrier = 95,
                                        .rate = 0.05, .dividend = 0.0,
                                        .volatility = 0.2, .maturity = 1.0};
        const auto coarse = discrete_mc(near, 200'000, 16);
        const double coarse_err = std::fabs(an::down_and_out_call_bgk(near, 16) - coarse.price);
        std::snprintf(detail, sizeof detail, "16 dates, H=95: err=%.4f", coarse_err);
        check("coarse near-barrier grid stays within 10%", coarse_err < 0.10 * coarse.price, detail);
    }

    std::printf("\n%d passed, %d failed\n", pass, fail);
    return fail > 0 ? 1 : 0;
}
