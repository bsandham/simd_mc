#include <simd_mc/simd_mc.hpp>
#include <simd_mc/engine/final_step_conditioning.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>

using namespace simd_mc;

static double quadrature(float spot, float barrier, float strike, float volatility,
                         float dt, barriers::Direction direction,
                         payoffs::OptionType option) {
    const double drift = (0.05 - 0.01 - 0.5 * volatility * volatility) * dt;
    const double mean = std::log(double(spot)) + drift;
    const double sd = volatility * std::sqrt(double(dt));
    constexpr int intervals = 100'000;
    double z_lo = direction == barriers::Direction::Down
        ? std::max(-9.0, (std::log(double(barrier)) - mean) / sd) : -9.0;
    double z_hi = direction == barriers::Direction::Up
        ? std::min(9.0, (std::log(double(barrier)) - mean) / sd) : 9.0;
    if (option == payoffs::OptionType::Call)
        z_lo = std::max(z_lo, (std::log(double(strike)) - mean) / sd);
    else
        z_hi = std::min(z_hi, (std::log(double(strike)) - mean) / sd);
    if (z_hi <= z_lo) return 0.0;
    const double step = (z_hi - z_lo) / intervals;
    double sum = 0.0;
    for (int i = 0; i <= intervals; ++i) {
        const double z = z_lo + i * step;
        const double terminal = std::exp(mean + sd * z);
        const bool survived = direction == barriers::Direction::Down
            ? terminal > barrier : terminal < barrier;
        const double payoff = survived ? (option == payoffs::OptionType::Call
            ? std::max(terminal - strike, 0.0)
            : std::max(strike - terminal, 0.0)) : 0.0;
        const double density = std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
        sum += (i == 0 || i == intervals ? 1 : (i % 2 ? 4 : 2)) * payoff * density;
    }
    return sum * step / 3.0;
}

int main() {
    models::GBM model{.risk_free_rate = 0.05f,
                      .dividend_yield = 0.01f, .volatility = 0.20f};
    constexpr float dt = 0.25f;
    const auto down_call = detail::conditional_final_payoff(100.0f, model,
        barriers::DownAndOut{.level = 95.0f}, payoffs::Call{.strike = 90.0f}, dt);
    const auto down_put = detail::conditional_final_payoff(100.0f, model,
        barriers::DownAndOut{.level = 90.0f}, payoffs::Put{.strike = 105.0f}, dt);
    const auto up_call = detail::conditional_final_payoff(100.0f, model,
        barriers::UpAndOut{.level = 110.0f}, payoffs::Call{.strike = 95.0f}, dt);
    const auto up_put = detail::conditional_final_payoff(100.0f, model,
        barriers::UpAndOut{.level = 105.0f}, payoffs::Put{.strike = 110.0f}, dt);
    assert(std::abs(down_call - quadrature(100, 95, 90, .2f, dt,
        barriers::Direction::Down, payoffs::OptionType::Call)) < 2e-4);
    assert(std::abs(down_put - quadrature(100, 90, 105, .2f, dt,
        barriers::Direction::Down, payoffs::OptionType::Put)) < 2e-4);
    assert(std::abs(up_call - quadrature(100, 110, 95, .2f, dt,
        barriers::Direction::Up, payoffs::OptionType::Call)) < 2e-4);
    assert(std::abs(up_put - quadrature(100, 105, 110, .2f, dt,
        barriers::Direction::Up, payoffs::OptionType::Put)) < 2e-4);

    SimConfig config{.n_paths = 100'003, .n_steps = 2, .n_threads = 4};
    auto conditioned = price_conditional_last_step(
        models::GBM{.volatility = .2f},
        barriers::DownAndOut{.level = 90.0f},
        payoffs::Call{.strike = 100.0f}, config);
    auto ordinary = price(models::GBM{.volatility = .2f},
        barriers::DownAndOut{.level = 90.0f},
        payoffs::Call{.strike = 100.0f}, config);
    assert(conditioned.paths_simulated == config.n_paths && !conditioned.truncated);
    assert(std::abs(conditioned.price - ordinary.price)
        < 5.0 * std::hypot(conditioned.std_error, ordinary.std_error));

    config.n_steps = 1;
    auto one_step = price_conditional_last_step(model,
        barriers::DownAndOut{.level = 95.0f},
        payoffs::Call{.strike = 90.0f}, config);
    const double expected = detail::conditional_final_payoff(100.0f, model,
        barriers::DownAndOut{.level = 95.0f},
        payoffs::Call{.strike = 90.0f}, 1.0f)
        * config.discount_factor();
    assert(one_step.paths_simulated == config.n_paths);
    assert(std::abs(one_step.price - expected) < 1e-10);
    assert(one_step.std_error < 1e-10);
}
