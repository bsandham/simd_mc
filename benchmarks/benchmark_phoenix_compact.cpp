// g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/benchmark_phoenix_compact.cpp -o /tmp/phoenix_compact
// taskset -c <allowed-cpu> /tmp/phoenix_compact [paths] [repeats]
#include <simd_mc/simd_mc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <utility>

using namespace simd_mc::structured;
using Clock = std::chrono::steady_clock;

template<class F, class G> std::pair<double, double> median_ms(int repeats, F full, G compact) {
    std::vector<double> full_times, compact_times;
    full(); compact(); // warm both before measuring
    auto measure = [](auto& fn, auto& times) {
        auto start = Clock::now();
        fn();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    };
    for (int i = 0; i < repeats; ++i) {
        if (i % 2 == 0) { measure(full, full_times); measure(compact, compact_times); }
        else { measure(compact, compact_times); measure(full, full_times); }
    }
    std::sort(full_times.begin(), full_times.end());
    std::sort(compact_times.begin(), compact_times.end());
    return {full_times[full_times.size()/2], compact_times[compact_times.size()/2]};
}

int main(int argc, char** argv) {
    const int paths = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 15;
    if (paths < 2 || repeats < 1) return 1;
    Market market{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
    std::printf("# paths=%d repeats=%d seed=42 workers=1 width=%zu\n", paths, repeats, static_cast<std::size_t>(simd_mc::simd_width));
    std::puts("case,sheets,full_ms,compact_ms,full_over_compact,full_mean,full_se,compact_mean,compact_se");
    struct Scenario { const char* name; int count; double barrier; bool quote_sheet; bool enhanced; };
    const Scenario scenarios[] = {
        {"early_exit", 1, 0.9, false, false},
        {"no_exit", 1, 0.0, false, false},
        {"quote_sheet", 8, 0.0, true, false},
        {"premium_buffer_call", 1, 0.95, false, true},
        {"premium_buffer_no_call", 1, 0.0, false, true},
    };
    for (const auto& scenario : scenarios) {
        const int count = scenario.count;
        std::vector<PhoenixTerms> terms;
        for (int i = 0; i < count; ++i) {
            const double barrier = scenario.quote_sheet && i != 7 ? 0.95 + i * 0.02 : scenario.barrier;
            terms.push_back({.reference_spots = {100, 100},
                .observation_times = {0.25, 0.5, 0.75, 1}, .payment_times = {0.25, 0.5, 0.75, 1},
                .coupon_barriers = {0.7, 0.7, 0.7, 0.7}, .coupon_rates = {0.02, 0.02, 0.02, 0.02},
                .autocall_barriers = {barrier, barrier, barrier, barrier},
                .notional = 100, .downside_barrier = 0.6, .memory = true});
            if (scenario.enhanced) {
                terms.back().downside_barrier = 0;
                terms.back().autocall_premium_rates = {0.01, 0.02, 0.03, 0.04};
                terms.back().maturity_buffer = BufferedPrincipal{.buffer = 0.1, .participation = 2};
            }
        }
        auto full = [&] { return simd::price_phoenix(market, terms, paths, 42, 1); };
        auto compact = [&] { return simd::price_phoenix_compact(market, terms, paths, 42, 1); };
        const auto [f, c] = median_ms(repeats, [&] { (void)full(); }, [&] { (void)compact(); });
        const auto a = full(), b = compact();
        std::printf("%s,%d,%.3f,%.3f,%.3f,%.6f,%.6f,%.6f,%.6f\n",
                    scenario.name,
                    count, f, c, f/c, a[0].mean, a[0].std_error, b[0].mean, b[0].std_error);
        for (int i = 0; i < count; ++i) {
            const double se = std::hypot(a[i].std_error, b[i].std_error);
            if (std::abs(a[i].mean - b[i].mean) > 5 * se + 1e-8) {
                std::fprintf(stderr, "statistical disagreement for case %s quote %d\n", scenario.name, i);
                return 2;
            }
        }
    }
}
