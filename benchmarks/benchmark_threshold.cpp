#include <simd_mc/simd_mc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

using namespace simd_mc;

template <typename Barrier>
void measure(const char* name, Barrier barrier, float volatility, int steps) {
    for (int threshold : {1, 2, 3, 4}) {
        SimConfig config{.n_paths = 100'000, .n_steps = steps,
                         .n_threads = 1, .compaction_threshold = threshold};
        models::GBM model{.volatility = volatility};
        price(model, barrier, payoffs::Call{}, config);
        std::array<double, 5> samples{};
        SimulationResult result;
        for (auto& ms : samples) {
            auto start = std::chrono::steady_clock::now();
            result = price(model, barrier, payoffs::Call{}, config);
            ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
        std::sort(samples.begin(), samples.end());
        std::printf("%s threshold=%d median_ms=%.3f paths=%d\n",
                    name, threshold, samples[2], result.paths_simulated);
    }
}

int main() {
    measure("down85", barriers::DownAndOut{.level = 85.0f}, 0.20f, 252);
    measure("down95", barriers::DownAndOut{.level = 95.0f}, 0.20f, 252);
    measure("down98", barriers::DownAndOut{.level = 98.0f}, 0.40f, 63);
    measure("bridge95", barriers::DownAndOutBridge{.level = 95.0f, .vol = 0.40f}, 0.40f, 63);
}
