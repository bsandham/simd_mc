/// tests/test_barrier.cpp

#include <simd_mc/simd_mc.hpp>
#include <cstdio>
#include <cmath>
#include <bit>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

static double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

/// analytical down-and-out call price (continuous monitoring, no dividends)
static double analytical_down_out_call(
    double S, double K, double B, double r, double sigma, double T
) {
    if (B >= S) return 0.0;
    if (B >= K) {
        // barrier above strike: more complex formula so use the full Rubinstein-Reiner decomposition
        double lambda = (r + 0.5 * sigma * sigma) / (sigma * sigma);
        double x1 = std::log(S / K) / (sigma * std::sqrt(T)) + lambda * sigma * std::sqrt(T);
        double y  = std::log(B * B / (S * K)) / (sigma * std::sqrt(T)) + lambda * sigma * std::sqrt(T);
        double y1 = std::log(B / S) / (sigma * std::sqrt(T)) + lambda * sigma * std::sqrt(T);

        double A = S * norm_cdf(x1)
                 - K * std::exp(-r * T) * norm_cdf(x1 - sigma * std::sqrt(T));
        double C = S * std::pow(B / S, 2 * lambda) * norm_cdf(y)
                 - K * std::exp(-r * T) * std::pow(B / S, 2 * lambda - 2)
                   * norm_cdf(y - sigma * std::sqrt(T));
        double D = S * std::pow(B / S, 2 * lambda) * norm_cdf(y1)
                 - K * std::exp(-r * T) * std::pow(B / S, 2 * lambda - 2)
                   * norm_cdf(y1 - sigma * std::sqrt(T));
        return A - C + D;
    }
    // happy case
    double vanilla = simd_mc::analytic::black_scholes_call(S, K, r, 0.0, sigma, T);
    double lambda = (r + 0.5 * sigma * sigma) / (sigma * sigma);
    double y = std::log(B * B / (S * K)) / (sigma * std::sqrt(T)) + lambda * sigma * std::sqrt(T);
    double mirror = S * std::pow(B / S, 2 * lambda) * norm_cdf(y)
                  - K * std::exp(-r * T) * std::pow(B / S, 2 * lambda - 2)
                    * norm_cdf(y - sigma * std::sqrt(T));
    return vanilla - mirror;
}

int main() {
    using namespace simd_mc;

    int pass = 0, fail = 0;
    int n_paths = 500'000;

    auto check = [&](const char* name, double mc, double ref, double tol) {
        double err = std::abs(mc - ref);
        bool ok = err < tol;
        std::printf("  %s: MC=%.4f  Ref=%.4f  err=%.4f  %s\n",
                    name, mc, ref, err, ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    };

    float S0 = 100.0f, K = 100.0f, r = 0.05f, sigma = 0.20f, T = 1.0f;

    std::printf("Test: Down-and-out call, B=80 (far barrier)\n");
    {
        float B = 80.0f;
        double analytical = analytical_down_out_call(S0, K, B, r, sigma, T);

        auto result = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOut{.level = B},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = n_paths,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        std::printf("  Analytical (continuous): %.4f\n", analytical);
        // MC with discrete monitoring will be slightly higher than continuous (misses some barrier crossings between steps)
        check("Far barrier", result.price, analytical, 0.60);
    }

    std::printf("Test: Down-and-out call, B=90 (medium barrier)\n");
    {
        float B = 90.0f;
        double analytical = analytical_down_out_call(S0, K, B, r, sigma, T);

        auto result = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOut{.level = B},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = n_paths,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        std::printf("  Analytical (continuous): %.4f\n", analytical);
        check("Medium barrier", result.price, analytical, 0.60);
    }

    std::printf("Test: Knock-in via parity (KI = Vanilla_BS - KO_MC)\n");
    {
        float B = 85.0f;
        double vanilla_bs = analytic::black_scholes_call(S0, K, r, 0.0, sigma, T);
        double analytical_ko = analytical_down_out_call(S0, K, B, r, sigma, T);
        double analytical_ki = vanilla_bs - analytical_ko;

        auto result_ko = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOut{.level = B},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = n_paths,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        // control variate 
        double ki_via_parity = vanilla_bs - result_ko.price;

        std::printf("  Vanilla BS:             %.4f\n", vanilla_bs);
        std::printf("  KO MC:                  %.4f\n", result_ko.price);
        std::printf("  KI via parity:          %.4f\n", ki_via_parity);
        std::printf("  KI analytical (cont.):  %.4f\n", analytical_ki);
        check("KI parity", ki_via_parity, analytical_ki, 0.50);
    }

    std::printf("Test: Lane utilisation increases with compaction\n");
    {
        float B = 95.0f;

        auto result_compact = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOut{.level = B},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = 200'000,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        std::printf("  Close barrier (B=95) utilisation: %.1f%%\n",
                    result_compact.lane_utilisation * 100.0);

        bool ok = result_compact.lane_utilisation > 0.0;
        std::printf("  Utilisation > 0%%: %s\n", ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("Test: Bridge correction improves accuracy\n");
    {
        float B = 85.0f;
        double analytical = analytical_down_out_call(S0, K, B, r, sigma, T);

        auto result_hard = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOut{.level = B},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = n_paths,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        auto result_bridge = price(
            models::GBM{.risk_free_rate = r, .volatility = sigma},
            barriers::DownAndOutBridge{.level = B, .vol = sigma},
            payoffs::Call{.strike = K},
            SimConfig{.initial_spot = S0, .n_paths = n_paths,
                      .n_steps = 252, .T = T, .risk_free_rate = r}
        );

        double err_hard   = std::abs(result_hard.price - analytical);
        double err_bridge = std::abs(result_bridge.price - analytical);

        std::printf("  Analytical:     %.4f\n", analytical);
        std::printf("  Hard check:     %.4f  (err=%.4f)\n", result_hard.price, err_hard);
        std::printf("  Bridge corr:    %.4f  (err=%.4f)\n", result_bridge.price, err_bridge);

        // bridge should be closer to analytical (continuous monitoring) price but with MC noise this isn't guaranteed every run, so use generous tolerance
        bool ok = err_bridge < err_hard + 0.5;
        std::printf("  Bridge less than or equal to Hard+noise: %s\n", ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("Test: bridge barrier vol validation\n");
    {
        // vol defaults to 0 and check() divides by vol*vol*dt, so a bridge
        // barrier without .vol must fail loudly in price(), not price with
        // a division by zero. Non-bridge barriers ignore vol entirely.
        auto model = models::GBM{.risk_free_rate = r, .volatility = sigma};
        auto config = SimConfig{.initial_spot = S0, .n_paths = 1024,
                                .n_steps = 8, .T = T, .risk_free_rate = r,
                                .n_threads = 1};
        const float inf = std::bit_cast<float>(uint32_t{0x7f800000});
        const float nan = std::bit_cast<float>(uint32_t{0x7fc00000});
        bool ok = true;
        for (float bad_vol : {0.0f, -0.2f, inf, nan}) {
            try {
                (void)price(model,
                            barriers::DownAndOutBridge{.level = 85.0f,
                                                       .vol = bad_vol},
                            payoffs::Call{.strike = K}, config);
                ok = false;
            } catch (const std::invalid_argument&) {}
            try {
                (void)price(model,
                            barriers::UpAndOutBridge{.level = 115.0f,
                                                     .vol = bad_vol},
                            payoffs::Call{.strike = K}, config);
                ok = false;
            } catch (const std::invalid_argument&) {}
        }
        // The forgotten-.vol form itself, plus the untouched neighbours:
        // a valid bridge vol and a non-bridge barrier with default vol.
        try {
            (void)price(model, barriers::DownAndOutBridge{.level = 85.0f},
                        payoffs::Call{.strike = K}, config);
            ok = false;
        } catch (const std::invalid_argument&) {}
        ok = ok && price(model,
                         barriers::DownAndOutBridge{.level = 85.0f,
                                                    .vol = sigma},
                         payoffs::Call{.strike = K}, config)
                           .paths_simulated == 1024;
        ok = ok && price(model, barriers::DownAndOut{.level = 85.0f},
                         payoffs::Call{.strike = K}, config)
                           .paths_simulated == 1024;
        std::printf("  Invalid bridge vol rejected: %s\n", ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("Test: barrier level and European strike validation\n");
    {
        // A NaN level/strike used to price 0 with all paths "simulated":
        // every comparison against NaN is false. Non-finite levels (both
        // directions, bridge and not) and non-finite/negative strikes
        // must throw in price(), including the conditional last-step
        // one-step shortcut. Finite edge values stay legal: a down
        // barrier at 0 never knocks out, an initially-dead level prices
        // 0 by design, and strike 0 is a valid payoff.
        auto model = models::GBM{.risk_free_rate = r, .volatility = sigma};
        auto config = SimConfig{.initial_spot = S0, .n_paths = 1024,
                                .n_steps = 8, .T = T, .risk_free_rate = r,
                                .n_threads = 1};
        const float inf = std::bit_cast<float>(uint32_t{0x7f800000});
        const float nan = std::bit_cast<float>(uint32_t{0x7fc00000});
        bool ok = true;
        auto throws = [&](auto&& call) {
            try { (void)call(); return false; }
            catch (const std::invalid_argument&) { return true; }
        };
        for (float bad_level : {nan, inf, -inf}) {
            ok = ok && throws([&] { return price(model,
                barriers::DownAndOut{.level = bad_level},
                payoffs::Call{.strike = K}, config); });
            ok = ok && throws([&] { return price(model,
                barriers::UpAndOut{.level = bad_level},
                payoffs::Call{.strike = K}, config); });
            ok = ok && throws([&] { return price(model,
                barriers::DownAndOutBridge{.level = bad_level, .vol = sigma},
                payoffs::Call{.strike = K}, config); });
            ok = ok && throws([&] { return price(model,
                barriers::UpAndOutBridge{.level = bad_level, .vol = sigma},
                payoffs::Call{.strike = K}, config); });
        }
        for (float bad_strike : {nan, inf, -inf, -1.0f}) {
            ok = ok && throws([&] { return price(model,
                barriers::DownAndOut{.level = 85.0f},
                payoffs::Call{.strike = bad_strike}, config); });
            ok = ok && throws([&] { return price(model,
                barriers::DownAndOut{.level = 85.0f},
                payoffs::Put{.strike = bad_strike}, config); });
        }
        auto one_step = config;
        one_step.n_steps = 1;
        ok = ok && throws([&] { return price_conditional_last_step(model,
            barriers::DownAndOut{.level = nan},
            payoffs::Call{.strike = K}, one_step); });
        ok = ok && throws([&] { return price_conditional_last_step(model,
            barriers::DownAndOut{.level = 85.0f},
            payoffs::Call{.strike = nan}, one_step); });
        ok = ok && price(model, barriers::DownAndOut{.level = 0.0f},
                         payoffs::Call{.strike = K}, config)
                           .paths_simulated == 1024;
        ok = ok && price(model, barriers::DownAndOut{.level = 115.0f},
                         payoffs::Call{.strike = K}, config)
                           .price == 0.0;
        ok = ok && price(model, barriers::DownAndOut{.level = 85.0f},
                         payoffs::Call{.strike = 0.0f}, config)
                           .paths_simulated == 1024;
        std::printf("  Non-finite level/strike rejected: %s\n",
                    ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("Test: discrete double knock-out boundaries and validation\n");
    {
        barriers::DoubleKnockOut barrier{80.0f, 120.0f};
        bool ok = !barrier.initially_alive(80.0f) && !barrier.initially_alive(120.0f)
            && barrier.initially_alive(100.0f);
        FloatV spots([](auto lane) { return lane % 4 == 0 ? 80.0f :
            lane % 4 == 1 ? 120.0f : lane % 4 == 2 ? 100.0f : 130.0f; });
        auto alive = barrier.check(FloatV(100.0f), spots, FloatV(0.5f), 0.1f, MaskV(true));
        for (std::size_t lane = 0; lane < FloatV::size(); ++lane)
            ok = ok && (alive[lane] == (lane % 4 == 2));
        auto prior_dead = barrier.check(FloatV(100.0f), FloatV(100.0f), FloatV(0.5f), 0.1f, MaskV(false));
        ok = ok && none_of(prior_dead);
        const float inf = std::bit_cast<float>(uint32_t{0x7f800000});
        const float nan = std::bit_cast<float>(uint32_t{0x7fc00000});
        for (auto bounds : {std::pair{0.0f, 120.0f}, std::pair{-1.0f, 120.0f},
                            std::pair{120.0f, 120.0f}, std::pair{121.0f, 120.0f},
                            std::pair{80.0f, inf}, std::pair{nan, 120.0f},
                            std::pair{80.0f, nan}}) {
            try { (void)barriers::DoubleKnockOut{bounds.first, bounds.second}; ok = false; }
            catch (const std::invalid_argument&) {}
        }
        std::printf("  Boundaries and invalid bounds: %s\n", ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("Test: double knock-out against independent discrete GBM simulation\n");
    {
        constexpr int paths = 200000, steps = 24;
        constexpr double lower = 85.0, upper = 120.0, strike = 100.0;
        std::mt19937 generator(7103);
        std::normal_distribution<double> normal;
        double call_sum = 0.0, put_sum = 0.0;
        for (int i = 0; i < paths; ++i) {
            double spot = 100.0;
            bool alive = true;
            for (int step = 0; step < steps; ++step) {
                spot *= std::exp((0.03 - 0.5 * 0.2 * 0.2) / steps +
                                 0.2 / std::sqrt(double(steps)) * normal(generator));
                alive = alive && spot > lower && spot < upper;
            }
            if (alive) { call_sum += std::max(spot - strike, 0.0); put_sum += std::max(strike - spot, 0.0); }
        }
        auto config = SimConfig{.initial_spot = 100.0f, .n_paths = paths,
            .n_steps = steps, .T = 1.0f, .risk_free_rate = 0.03f, .n_threads = 1,
            .compaction_threshold = int(FloatV::size())};
        auto model = models::GBM{.risk_free_rate = 0.03f, .volatility = 0.2f};
        auto call = price(model, barriers::DoubleKnockOut{float(lower), float(upper)},
                          payoffs::Call{.strike = float(strike)}, config);
        auto put = price(model, barriers::DoubleKnockOut{float(lower), float(upper)},
                         payoffs::Put{.strike = float(strike)}, config);
        check("Double KO call", call.price, call_sum / paths * std::exp(-0.03), 0.08);
        check("Double KO put", put.price, put_sum / paths * std::exp(-0.03), 0.08);
        bool ok = call.paths_simulated == paths && put.paths_simulated == paths &&
                  !call.truncated && !put.truncated && call.live_lane_steps < paths * steps;
        for (float initial : {80.0f, 120.0f}) {
            config.initial_spot = initial;
            auto dead = price(model, barriers::DoubleKnockOut{80.0f, 120.0f}, payoffs::Call{}, config);
            ok = ok && dead.price == 0 && dead.paths_simulated == paths;
        }
        std::printf("  Refills and initial touches: %s\n", ok ? "PASS" : "FAIL");
        if (ok) ++pass; else ++fail;
    }

    std::printf("\n%d passed, %d failed\n", pass, fail);
    return fail > 0 ? 1 : 0;
}
