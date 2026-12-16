// Change the quote count. Both sides use the same fixed-lane engine and seed.
#include <simd_mc/api/batch.hpp>
#include <benchmark/benchmark.h>

template<bool shared>
static void Batch(benchmark::State& state) {
    using namespace simd_mc;
    const models::GBM model{.risk_free_rate = 0.05f, .volatility = 0.20f};
    const SimConfig config{.n_paths = 8192, .n_steps = 252, .n_threads = 1};
    std::vector<BatchQuote> quotes;
    for (int i = 0; i < state.range(0); ++i)
        quotes.push_back({.barrier = 80.f, .strike = 90.f + 2.f * i});

    for (auto _ : state) {
        auto run = [&](std::span<const BatchQuote> group) {
            auto result = price_batch(model, group, config);
            benchmark::DoNotOptimize(result.quotes.data());
            benchmark::ClobberMemory();
        };
        if (shared) run(quotes);
        else for (const auto& quote : quotes) run({&quote, 1});
    }
}

BENCHMARK_TEMPLATE(Batch, false)->Name("Separate")->Arg(1)->Arg(4)->Arg(8);
BENCHMARK_TEMPLATE(Batch, true)->Name("Shared")->Arg(1)->Arg(4)->Arg(8);
BENCHMARK_MAIN();
