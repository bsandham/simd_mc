// g++-14 -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/benchmark_batch_compact.cpp -o /tmp/batch_compact
// OMP_NUM_THREADS=1 taskset -c <allowed-cpu> /tmp/batch_compact [paths] [repeats]
#include <simd_mc/simd_mc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace simd_mc;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    const int paths = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 9;
    if (paths < 2 || repeats < 1) return 1;
    const models::GBM model{.risk_free_rate = 0.05f, .volatility = 0.20f};
    const SimConfig config{.n_paths = paths, .n_steps = 252, .n_threads = 1};
    std::printf("# paths=%d repeats=%d steps=252 workers=1 width=%zu\n", paths, repeats, std::size_t(simd_width));
    std::puts("case,quotes,fixed_ms,compact_ms,fixed_over_compact,quote,fixed_price,fixed_se,compact_price,compact_se,fixed_util,compact_util,fixed_issued,compact_issued,fixed_live,compact_live");
    for (int scenario = 0; scenario < 3; ++scenario) {
        std::vector<BatchQuote> quotes;
        for (int i = 0; i < 8; ++i) {
            const float barrier = scenario == 0 ? 98.f - i * .25f : scenario == 1 ? 50.f + i : 85.f + i * 1.5f;
            quotes.push_back(BatchQuote{.barrier = barrier, .strike = 90.f + i * 2.f});
        }
        auto fixed = [&] { return price_batch(model, quotes, config); };
        auto compact = [&] { return price_batch_compact(model, quotes, config); };
        (void)fixed(); (void)compact();
        std::vector<double> f, c;
        auto measure = [](auto& fn, auto& times) {
            const auto start = Clock::now();
            auto result = fn();
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            if (result.quotes.empty()) std::abort();
        };
        for (int i = 0; i < repeats; ++i) {
            if (i % 2 == 0) { measure(fixed, f); measure(compact, c); }
            else { measure(compact, c); measure(fixed, f); }
        }
        std::sort(f.begin(), f.end()); std::sort(c.begin(), c.end());
        const auto a = fixed(), b = compact();
        for (std::size_t i = 0; i < quotes.size(); ++i) {
            const auto& x = a.quotes[i]; const auto& y = b.quotes[i];
            std::printf("%s,%zu,%.3f,%.3f,%.3f,%zu,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%lld,%lld,%lld,%lld\n",
                scenario == 0 ? "near" : scenario == 1 ? "remote" : "mixed", quotes.size(),
                f[f.size()/2], c[c.size()/2], f[f.size()/2]/c[c.size()/2], i,
                x.price, x.std_error, y.price, y.std_error, x.lane_utilisation, y.lane_utilisation,
                static_cast<long long>(x.issued_lane_steps), static_cast<long long>(y.issued_lane_steps),
                static_cast<long long>(x.live_lane_steps), static_cast<long long>(y.live_lane_steps));
            if (std::abs(x.price-y.price) > 5 * std::hypot(x.std_error, y.std_error) + 1e-8) {
                std::fprintf(stderr, "statistical disagreement: case=%d quote=%zu\n", scenario, i);
                return 2;
            }
        }
    }
}
