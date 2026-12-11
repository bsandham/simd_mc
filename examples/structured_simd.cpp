// Vectorised structured pricing: the same 8-sheet rainbow and Phoenix sheets
// as benchmarks/structured_benchmark.cpp, priced by simd::price_rainbow /
// simd::price_phoenix with one SIMD lane per path (float, lane = path).
//
// Compile and check the generated assembly for vector operations and the
// absence of scalar libm calls:
//
//   g++ -std=c++23 -O3 -march=native -ffast-math -S -Isrc -Ibuild/_deps/simd_mc_sobol-src/src examples/structured_simd.cpp -o /tmp/structured_simd.s
//   grep -c "call.*expf" /tmp/structured_simd.s    # expect 0
//   grep -c "call.*logf" /tmp/structured_simd.s    # expect 0
//   grep -c "call.*sinf" /tmp/structured_simd.s    # expect 0
//   grep -c "call.*cosf" /tmp/structured_simd.s    # expect 0
//   grep -c "vfmadd"    /tmp/structured_simd.s     # expect > 0
//   grep -c "vcmpps"    /tmp/structured_simd.s     # expect > 0
//
// The reference values (QuantLib Stulz 15.51853, Black-Scholes 10.45058) and
// the scalar engine's splitmix64 stream are quoted for comparison; this engine
// uses digitally shifted Sobol draws. Compare the means statistically.

#include <simd_mc/structured/engine_simd.hpp>
#include <cstdio>
#include <vector>
using namespace simd_mc::structured;

int main(int argc, char** argv) {
    std::size_t paths = 100000;
    if (argc > 1) paths = static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10));
    Market m{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};

    std::vector<RainbowTerms> rainbow;
    for (int i = 0; i < 8; ++i)
        rainbow.push_back({.reference_spots = {100, 100}, .maturity = 1, .payment_time = 1,
                           .strike = 1.0 + 0.01 * i, .notional = 100, .best_of = true, .is_call = true});
    auto r = simd::price_rainbow(m, rainbow, paths, 42);
    std::printf("simd_rainbow paths=%zu\n", paths);
    for (std::size_t i = 0; i < r.size(); ++i)
        std::printf("  strike %.2f  mean %.9f  se %.9f  diff %.9f  diff_se %.9f\n",
                    1.0 + 0.01 * i, r[i].mean, r[i].std_error, r[i].difference, r[i].difference_std_error);

    std::vector<PhoenixTerms> phoenix;
    for (int i = 0; i < 8; ++i)
        phoenix.push_back({.reference_spots = {100, 100},
                           .observation_times = {0.25, 0.5, 0.75, 1.0},
                           .payment_times = {0.25, 0.5, 0.75, 1.0},
                           .coupon_barriers = {0.7, 0.7, 0.7, 0.7},
                           .coupon_rates = {0.02, 0.02, 0.02, 0.02},
                           .autocall_barriers = {1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i},
                           .notional = 100, .downside_barrier = 0.6, .memory = true});
    auto p = simd::price_phoenix(m, phoenix, paths, 42);
    std::printf("simd_phoenix paths=%zu\n", paths);
    for (std::size_t i = 0; i < p.size(); ++i)
        std::printf("  autocall %.2f  mean %.9f  se %.9f  diff %.9f  diff_se %.9f\n",
                    1.0 + 0.01 * i, p[i].mean, p[i].std_error, p[i].difference, p[i].difference_std_error);

    std::printf("reference: QuantLib Stulz 15.51853, scalar-engine rainbow 15.60394 +/- 0.05327\n");
    return 0;
}
