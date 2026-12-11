// Machine-independent structured-product benchmark.
//
// Raw milliseconds are machine dependent and, worse, drift with turbo clocks
// and neighbour load. This harness therefore reports what does carry across
// machines:
//
//   * the speedup of the vectorised engine over the scalar engine measured in
//     the same process, back to back — the ratio cancels CPU speed, cache size
//     and clock behaviour;
//   * normalised cost: nanoseconds and reference cycles per path;
//   * a provenance header (CPU model, compiler, flags, SIMD width) so any
//     number is always labelled with what produced it.
//
// Compile and run:
//   g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/benchmark_structured_simd.cpp -o /tmp/bsimd
//   /tmp/bsimd [paths] [repeats] [workers]
//
// It also verifies the two engines agree statistically, so a timing run that
// silently broke the maths fails instead of printing a nice number.

#include <simd_mc/simd_mc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#define HAVE_TSC 1
#endif

using namespace simd_mc::structured;
using Clock = std::chrono::steady_clock;

namespace {

// --- provenance ------------------------------------------------------------

std::string cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("model name", 0) == 0) {
            const auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string s = line.substr(colon + 1);
                while (!s.empty() && s.front() == ' ') s.erase(s.begin());
                return s;
            }
        }
    return "unknown";
}

const char* isa_name() {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#elif defined(__AVX__)
    return "avx";
#else
    return "sse";
#endif
}

void header(std::size_t paths, std::size_t repeats) {
    std::printf("# simd_mc structured benchmark\n");
    std::printf("# cpu: %s\n", cpu_model().c_str());
    std::printf("# isa: %s  simd_width: %d floats\n", isa_name(),
                static_cast<int>(simd_mc::simd_width));
    std::printf("# compiler: %s\n",
#if defined(__GNUC__) && !defined(__clang__)
                ("gcc " __VERSION__)
#elif defined(__clang__)
                ("clang " __VERSION__)
#else
                "unknown"
#endif
    );
    std::printf("# flags: -O3 -march=native -ffast-math -fopenmp\n");
    std::printf("# paths: %zu  repeats: %zu  metric: median of timed repetitions\n", paths, repeats);
}

// --- timing ----------------------------------------------------------------

struct Timing {
    double median_ms = 0.0;
    double min_ms = 0.0;
    double cycles_per_path = 0.0;
};

template <class Fn>
Timing measure(std::size_t paths, std::size_t repeats, Fn&& fn) {
    std::vector<double> ms;
    std::vector<std::uint64_t> cycles;
    ms.reserve(repeats);
    cycles.reserve(repeats);
    for (std::size_t i = 0; i <= repeats; ++i) {   // run 0 is warm-up
        const auto t0 = Clock::now();
        const std::uint64_t c0 =
#ifdef HAVE_TSC
            __rdtsc();
#else
            0;
#endif
        fn();
        const std::uint64_t c1 =
#ifdef HAVE_TSC
            __rdtsc();
#else
            0;
#endif
        const auto t1 = Clock::now();
        if (i == 0) continue;
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        cycles.push_back(c1 - c0);
    }
    std::sort(ms.begin(), ms.end());
    std::sort(cycles.begin(), cycles.end());
    Timing t;
    t.median_ms = ms[ms.size() / 2];
    t.min_ms = ms.front();
    t.cycles_per_path = static_cast<double>(cycles[cycles.size() / 2]) /
                        static_cast<double>(paths);
    return t;
}

// --- workloads -------------------------------------------------------------

std::vector<Phoenix> phoenix_scalar() {
    std::vector<Phoenix> out;
    for (int i = 0; i < 8; ++i)
        out.emplace_back(PhoenixTerms{{100, 100}, {0.25, 0.5, 0.75, 1}, {0.25, 0.5, 0.75, 1},
                                      {0.7, 0.7, 0.7, 0.7}, {0.02, 0.02, 0.02, 0.02},
                                      {1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i, 1.0 + 0.01 * i},
                                      100, 0.6, true});
    return out;
}

std::vector<PhoenixTerms> phoenix_terms() {
    std::vector<PhoenixTerms> out;
    for (int i = 0; i < 8; ++i)
        out.push_back({.reference_spots = {100, 100},
                       .observation_times = {0.25, 0.5, 0.75, 1},
                       .payment_times = {0.25, 0.5, 0.75, 1},
                       .coupon_barriers = {0.7, 0.7, 0.7, 0.7},
                       .coupon_rates = {0.02, 0.02, 0.02, 0.02},
                       .autocall_barriers = {1.0 + 0.01 * i, 1.0 + 0.01 * i,
                                             1.0 + 0.01 * i, 1.0 + 0.01 * i},
                       .notional = 100, .downside_barrier = 0.6, .memory = true});
    return out;
}

std::vector<Rainbow> rainbow_scalar() {
    std::vector<Rainbow> out;
    for (int i = 0; i < 8; ++i)
        out.emplace_back(RainbowTerms{{100, 100}, 1, 1, 1.0 + 0.01 * i, 100, true, true});
    return out;
}

std::vector<RainbowTerms> rainbow_terms() {
    std::vector<RainbowTerms> out;
    for (int i = 0; i < 8; ++i)
        out.push_back({.reference_spots = {100, 100}, .maturity = 1, .payment_time = 1,
                       .strike = 1.0 + 0.01 * i, .notional = 100, .best_of = true, .is_call = true});
    return out;
}

// The engines use different RNG streams, so agreement is statistical.
bool agree(const std::vector<QuoteResult>& a, const std::vector<QuoteResult>& b,
           double sigmas, const char* label) {
    bool ok = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double combined =
            std::sqrt(a[i].std_error * a[i].std_error + b[i].std_error * b[i].std_error);
        const double delta = std::abs(a[i].mean - b[i].mean);
        if (delta > sigmas * combined) {
            std::printf("# WARNING %s quote %zu differs by %.4f (%.1f combined SE)\n",
                        label, i, delta, delta / combined);
            ok = false;
        }
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    std::size_t paths = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100000;
    std::size_t repeats = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 25;
    if (paths < 2 || repeats < 1) {
        std::fprintf(stderr, "usage: %s [paths>=2] [repeats>=1]\n", argv[0]);
        return 1;
    }
    const int workers = argc > 3 ? std::atoi(argv[3]) : 0;

    Market m{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
    const auto ph = phoenix_scalar();
    const auto pt = phoenix_terms();
    const auto rb = rainbow_scalar();
    const auto rt = rainbow_terms();

    header(paths, repeats);
    std::puts("case,engine,workers,median_ms,min_ms,ns_per_path,cycles_per_path");

    const auto scalar_phoenix   = measure(paths, repeats, [&] { (void)scalar::price(m, ph, paths, 42, 1); });
    const auto scalar_rainbow   = measure(paths, repeats, [&] { (void)scalar::price(m, rb, paths, 42, 1); });
    const auto simd1_phoenix    = measure(paths, repeats, [&] { (void)simd::price_phoenix(m, pt, paths, 42, 1); });
    const auto simd1_rainbow    = measure(paths, repeats, [&] { (void)simd::price_rainbow(m, rt, paths, 42, 1); });
    const auto simdN_phoenix    = measure(paths, repeats, [&] { (void)simd::price_phoenix(m, pt, paths, 42, workers); });
    const auto simdN_rainbow    = measure(paths, repeats, [&] { (void)simd::price_rainbow(m, rt, paths, 42, workers); });

    auto row = [&](const char* name, const char* engine, int w, const Timing& t) {
        const double ns = t.median_ms * 1e6 / static_cast<double>(paths);
        std::printf("%s,%s,%d,%.3f,%.3f,%.3f,%.1f\n", name, engine, w,
                    t.median_ms, t.min_ms, ns, t.cycles_per_path);
    };
    row("rainbow8", "scalar", 1, scalar_rainbow);
    row("rainbow8", "simd", 1, simd1_rainbow);
    row("rainbow8", "simd", workers, simdN_rainbow);
    row("phoenix8", "scalar", 1, scalar_phoenix);
    row("phoenix8", "simd", 1, simd1_phoenix);
    row("phoenix8", "simd", workers, simdN_phoenix);

    // Portable numbers: the ratio, not the milliseconds.
    std::puts("#");
    std::puts("# machine-independent comparison (same process, same inputs)");
    std::puts("case,scalar_ns_per_path,simd_ns_per_path,speedup_scalar_over_simd");
    auto ratio = [&](const char* name, const Timing& s, const Timing& v) {
        const double ss = s.median_ms / static_cast<double>(paths) * 1e6;
        const double vv = v.median_ms / static_cast<double>(paths) * 1e6;
        std::printf("%s,%.3f,%.3f,%.2fx\n", name, ss, vv, ss / vv);
    };
    std::puts("# pure vectorisation gain (both single-worker, 1 to 1)");
    ratio("rainbow8", scalar_rainbow, simd1_rainbow);
    ratio("phoenix8", scalar_phoenix, simd1_phoenix);
    std::puts("# total (scalar single-worker baseline vs vectorised at requested workers)");
    ratio("rainbow8", scalar_rainbow, simdN_rainbow);
    ratio("phoenix8", scalar_phoenix, simdN_phoenix);

    // Correctness gate: a timing run must not hide a broken kernel.
    const auto q_scalar_p = scalar::price(m, ph, paths, 42, 1);
    const auto q_simd_p   = simd::price_phoenix(m, pt, paths, 42, workers);
    const auto q_scalar_r = scalar::price(m, rb, paths, 42, 1);
    const auto q_simd_r   = simd::price_rainbow(m, rt, paths, 42, workers);
    const bool ok = agree(q_scalar_p, q_simd_p, 5.0, "phoenix") &
                    agree(q_scalar_r, q_simd_r, 5.0, "rainbow");
    std::printf("# agreement: %s\n", ok ? "within 5 combined standard errors" : "FAILED");
    return ok ? 0 : 2;
}
