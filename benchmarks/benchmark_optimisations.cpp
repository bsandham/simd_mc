#include <simd_mc/simd_mc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

using namespace simd_mc;

template <typename F>
auto median_run(F&& run) {
    using Result = decltype(run());
    std::array<double, 3> samples{};
    Result result;
    run();
    for (double& ms : samples) {
        const auto start = std::chrono::steady_clock::now();
        result = run();
        ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return std::pair{samples[1], result};
}

int main() {
    for (int steps : {2, 16, 63, 252}) {
        SimConfig config{.n_paths = 100'000, .n_steps = steps, .n_threads = 1};
        auto ordinary = median_run([&] {
            return price(models::GBM{.volatility = .20f},
                barriers::DownAndOut{.level = 90.0f},
                payoffs::Call{}, config);
        });
        auto conditional = median_run([&] {
            return price_conditional_last_step(models::GBM{.volatility = .20f},
                barriers::DownAndOut{.level = 90.0f},
                payoffs::Call{}, config);
        });
        const double ordinary_work = ordinary.first * ordinary.second.std_error
            * ordinary.second.std_error;
        const double conditional_work = conditional.first * conditional.second.std_error
            * conditional.second.std_error;
        std::printf("conditional steps=%d ordinary_ms=%.3f conditional_ms=%.3f "
                    "cost_variance_ratio=%.3f\n", steps, ordinary.first,
                    conditional.first, conditional_work / ordinary_work);
    }

    for (float barrier : {95.0f, 98.0f, 99.0f}) {
        for (int steps : {2, 16}) {
            SimConfig config{.n_paths = 100'000, .n_steps = steps, .n_threads = 1};
            auto ordinary = median_run([&] {
                return price(models::GBM{.volatility = .20f},
                    barriers::DownAndOut{.level = barrier}, payoffs::Call{}, config);
            });
            auto conditional = median_run([&] {
                return price_conditional_last_step(models::GBM{.volatility = .20f},
                    barriers::DownAndOut{.level = barrier}, payoffs::Call{}, config);
            });
            const double ratio = conditional.first * conditional.second.std_error
                * conditional.second.std_error / (ordinary.first
                * ordinary.second.std_error * ordinary.second.std_error);
            std::printf("conditional barrier=%.0f steps=%d ordinary_ms=%.3f "
                        "conditional_ms=%.3f cost_variance_ratio=%.3f\n",
                        barrier, steps, ordinary.first, conditional.first, ratio);
        }
    }

    constexpr std::array quotes{
        BatchQuote{.barrier = 70.f, .strike = 90.f},
        BatchQuote{.barrier = 70.f, .strike = 100.f},
        BatchQuote{.barrier = 75.f, .strike = 90.f},
        BatchQuote{.barrier = 75.f, .strike = 100.f},
        BatchQuote{.barrier = 80.f, .strike = 90.f},
        BatchQuote{.barrier = 80.f, .strike = 100.f},
        BatchQuote{.barrier = 85.f, .strike = 90.f},
        BatchQuote{.barrier = 85.f, .strike = 100.f}
    };
    SimConfig config{.n_paths = 100'000, .n_steps = 252, .n_threads = 1};
    auto separate = median_run([&] {
        double total = 0.0;
        for (const auto& q : quotes) {
            total += price(models::GBM{.volatility = .20f},
                barriers::DownAndOut{.level = q.barrier},
                payoffs::Call{.strike = q.strike}, config).price;
        }
        return total;
    });
    auto batch = median_run([&] {
        return price_batch(models::GBM{.volatility = .20f}, quotes, config);
    });
    std::printf("batch quotes=%zu separate_ms=%.3f shared_ms=%.3f "
                "speedup=%.2fx paths_each=%d\n", quotes.size(),
                separate.first, batch.first, separate.first / batch.first,
                batch.second.quotes.front().paths_simulated);

    for (int threads : {1, 4, 8, 20}) {
        SimConfig parallel_config{.n_paths = 200'000, .n_steps = 252,
                                  .n_threads = threads};
        auto measurement = median_run([&] {
            return price(models::GBM{.volatility = .20f},
                barriers::DownAndOut{.level = 95.0f},
                payoffs::Call{}, parallel_config);
        });
        std::printf("parallel threads=%d median_ms=%.3f paths=%d\n",
                    threads, measurement.first,
                    measurement.second.paths_simulated);
    }
}
