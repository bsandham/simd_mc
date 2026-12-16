// Vary the highest down barrier relative to spot 100. Higher barriers kill more paths.
#include <simd_mc/api/batch.hpp>
#include <benchmark/benchmark.h>

template<bool compact>
static void Barrier(benchmark::State& state) {
    using namespace simd_mc;
    const models::GBM model{.risk_free_rate = 0.05f, .volatility = 0.20f};
    const SimConfig config{.n_paths = 8192, .n_steps = 252, .n_threads = 1};
    std::vector<BatchQuote> quotes;
    for (int i = 0; i < 8; ++i)
        quotes.push_back({.barrier = float(state.range(0)) - 0.25f * i, .strike = 90.f + 2.f * i});

    for (auto _ : state) {
        auto result = compact ? price_batch_compact(model, quotes, config)
                              : price_batch(model, quotes, config);
        benchmark::DoNotOptimize(result.quotes.data());
        benchmark::ClobberMemory();
    }
}

BENCHMARK_TEMPLATE(Barrier, false)->Name("Fixed")->Arg(50)->Arg(85)->Arg(98);
BENCHMARK_TEMPLATE(Barrier, true)->Name("Compact")->Arg(50)->Arg(85)->Arg(98);
BENCHMARK_MAIN();
