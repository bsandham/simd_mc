// Autocall level as a percentage of initial spot. Zero disables early redemption.
#include <simd_mc/structured/engine_simd.hpp>
#include <benchmark/benchmark.h>

template<bool compact>
static void Phoenix(benchmark::State& state) {
    using namespace simd_mc::structured;
    const Market market{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
    const std::vector<PhoenixTerms> terms{{
        .reference_spots = {100, 100},
        .observation_times = {0.25, 0.5, 0.75, 1},
        .payment_times = {0.25, 0.5, 0.75, 1},
        .coupon_barriers = {0.7, 0.7, 0.7, 0.7},
        .coupon_rates = {0.02, 0.02, 0.02, 0.02},
        .autocall_barriers = std::vector<double>(4, state.range(0) / 100.0),
        .notional = 100, .downside_barrier = 0.6, .memory = true}};

    for (auto _ : state) {
        auto result = compact ? simd::price_phoenix_compact(market, terms, 32768, 42, 1)
                              : simd::price_phoenix(market, terms, 32768, 42, 1);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
}

BENCHMARK_TEMPLATE(Phoenix, false)->Name("Fixed")->Arg(0)->Arg(90)->Arg(110);
BENCHMARK_TEMPLATE(Phoenix, true)->Name("Compact")->Arg(0)->Arg(90)->Arg(110);
BENCHMARK_MAIN();
