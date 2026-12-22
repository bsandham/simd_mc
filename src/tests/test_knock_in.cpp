#include <simd_mc/api/knock_in.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

int main() {
    using namespace simd_mc;
    models::GBM model{.risk_free_rate = .05f, .dividend_yield = .02f, .volatility = .2f};
    SimConfig cfg{.initial_spot = 100.f, .n_paths = 30000, .n_steps = 32,
                  .T = 1.f, .risk_free_rate = .03f, .n_threads = 1};
    auto barrier = barriers::DownAndOut{.level = 90.f};
    auto payoff = payoffs::Call{.strike = 100.f};
    auto ki = price_knock_in(model, barrier, payoff, cfg);
    auto ko = price(model, barrier, payoff, cfg);
    // Black-Scholes expectation under drift r_model-q, discounted at r_config.
    constexpr double vanilla = 9.413403383853023;
    assert(std::abs(ki.price + ko.price - vanilla) < 0.00002);
    assert(ki.std_error == ko.std_error);
    assert(ki.paths_simulated == ko.paths_simulated);
    assert(ki.lane_utilisation == ko.lane_utilisation);
    auto hit = price_knock_in(model, barriers::DownAndOut{.level = 100.f}, payoff, cfg);
    assert(std::abs(hit.price - vanilla) < 0.00002);
    assert(hit.std_error == 0.0);
    auto one_step_cfg = cfg;
    one_step_cfg.n_steps = 1;
    one_step_cfg.n_paths = 100000;
    auto one_step = price_knock_in(model, barrier, payoffs::Put{.strike = 100.f}, one_step_cfg);
    // E[(100-S_T) 1{S_T <= 90}], integrated over the lognormal distribution.
    assert(std::abs(one_step.price - 5.506335040560275) < 5 * one_step.std_error + .0001);
    auto invalid = [&](auto bad_model, auto bad_barrier, auto bad_payoff, auto bad_cfg) {
        try { (void)price_knock_in(bad_model, bad_barrier, bad_payoff, bad_cfg); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto bad = cfg;
    bad.risk_free_rate = std::numeric_limits<float>::infinity();
    assert(invalid(model, barrier, payoff, bad));
    bad = cfg;
    bad.risk_free_rate = 1000.f;
    assert(invalid(model, barrier, payoff, bad));
    assert(invalid(model, barriers::DownAndOut{.level = std::numeric_limits<float>::quiet_NaN()}, payoff, cfg));
    assert(invalid(model, barriers::DownAndOutBridge{.level = 100.f, .vol = .3f}, payoff, cfg));
    auto extreme = model;
    extreme.risk_free_rate = 3e38f;
    extreme.dividend_yield = -3e38f;
    extreme.volatility = 0.f;
    bad = cfg; bad.T = 1e-37f; bad.n_steps = 1; bad.risk_free_rate = 0.f;
    assert(invalid(extreme, barriers::UpAndOut{.level = 3e38f}, payoff, bad));
    extreme = model; extreme.volatility = 1e-20f;
    assert(invalid(extreme, barriers::DownAndOutBridge{.level = 90.f, .vol = 1e-20f}, payoff, cfg));
    bad = cfg; bad.T = std::numeric_limits<float>::min(); bad.n_steps = 2;
    assert(invalid(model, barrier, payoff, bad));
    // Bad configs throw like price(), even on the initially-dead shortcut
    // (level == spot) that returns the vanilla without simulating.
    for (int field = 0; field < 4; ++field) {
        bad = cfg;
        if (field == 0) bad.n_paths = 0;
        if (field == 1) bad.n_steps = 0;
        if (field == 2) bad.n_threads = -1;
        if (field == 3) bad.compaction_threshold = -1;
        assert(invalid(model, barrier, payoff, bad));
        assert(invalid(model, barriers::DownAndOut{.level = 100.f}, payoff, bad));
        bad.T = 0.f;
        assert(invalid(model, barrier, payoff, bad));
    }
    bad = cfg; bad.n_paths = -100; bad.n_steps = -32;
    assert(invalid(model, barrier, payoff, bad));
    auto double_barrier = barriers::DoubleKnockOut(80.f, 120.f);
    auto double_ki = price_knock_in(model, double_barrier, payoff, cfg);
    auto double_ko = price(model, double_barrier, payoff, cfg);
    assert(std::abs(double_ki.price + double_ko.price - vanilla) < 0.00002);
    assert(double_ki.std_error == double_ko.std_error);
    auto double_hit = price_knock_in(model, barriers::DoubleKnockOut(100.f, 120.f), payoff, cfg);
    assert(std::abs(double_hit.price - vanilla) < 0.00002);
    auto noisy_cfg = cfg;
    noisy_cfg.n_paths = 1;
    noisy_cfg.n_steps = 1;
    auto negative = price_knock_in(models::GBM{}, barriers::DownAndOut{.level = 1.f},
                                   payoffs::Call{}, noisy_cfg);
    auto noisy_ko = price(models::GBM{}, barriers::DownAndOut{.level = 1.f},
                          payoffs::Call{}, noisy_cfg);
    const double noisy_vanilla = detail::knock_in_vanilla(models::GBM{}, payoffs::Call{}, noisy_cfg);
    assert(std::abs(negative.price - (noisy_vanilla - noisy_ko.price)) < 1e-12);
    // This checks negative samples when present without assuming a particular
    // first Sobol lane across SIMD widths.
    auto bridge = price_knock_in(model, barriers::DownAndOutBridge{.level = 90.f, .vol = .2f}, payoff, cfg);
    auto bridge_ko = price(model, barriers::DownAndOutBridge{.level = 90.f, .vol = .2f}, payoff, cfg);
    assert(std::abs(bridge.price + bridge_ko.price - vanilla) < 0.00002);
    assert(bridge.std_error == bridge_ko.std_error);
    model.volatility = 0.f;
    cfg.n_steps = 1;
    auto deterministic = price_knock_in(model, barriers::UpAndOut{.level = 101.f}, payoff, cfg);
    assert(std::abs(deterministic.price - std::exp(-.03) * (100 * std::exp(.03) - 100)) < 0.00002);
    cfg.T = 0.f;
    auto expired = price_knock_in(model, barriers::DownAndOut{.level = 100.f}, payoffs::Put{.strike = 110.f}, cfg);
    assert(std::abs(expired.price - 10.) < 1e-9);
    std::puts("knock-in parity passed");
}
