// End-to-end, sequential request latency. Build with the normal CMake flags.
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include <simd_mc/simd_mc.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace simd_mc;
using Clock = std::chrono::steady_clock;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void pin_workers(int count) {
#if defined(_WIN32) && defined(_OPENMP)
    require(GetActiveProcessorGroupCount() == 1,
            "This affinity harness supports one Windows processor group");
    DWORD_PTR allowed = 0, system = 0;
    require(GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system),
            "GetProcessAffinityMask failed");
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    require(bytes > 0, "Cannot query CPU topology");
    std::vector<unsigned char> buffer(bytes);
    require(GetLogicalProcessorInformationEx(RelationProcessorCore,
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
        &bytes), "Cannot read CPU topology");
    struct Core { DWORD_PTR mask; unsigned efficiency; bool smt; };
    std::vector<Core> cores;
    for (DWORD offset = 0; offset < bytes;) {
        const auto* item = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
            buffer.data() + offset);
        require(item->Size > 0, "Invalid CPU topology entry");
        const auto& p = item->Processor;
        for (WORD group = 0; group < p.GroupCount; ++group) {
            if (p.GroupMask[group].Group != 0) continue;
            const auto mask = p.GroupMask[group].Mask & allowed;
            if (mask) cores.push_back({mask, p.EfficiencyClass,
                                      bool(p.Flags & LTP_PC_SMT)});
        }
        offset += item->Size;
    }
    // Higher efficiency class is faster. SMT also identifies P cores on hosts
    // whose Windows topology reports one efficiency class for this hybrid CPU.
    std::stable_sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
        if (a.efficiency != b.efficiency) return a.efficiency > b.efficiency;
        return a.smt > b.smt;
    });
    require(count > 0 && count <= int(cores.size()), "Not enough physical cores");
    std::vector<DWORD_PTR> masks;
    DWORD_PTR process_mask = 0;
    for (int i = 0; i < count; ++i) {
        require(cores[i].efficiency == cores[0].efficiency
                && cores[i].smt == cores[0].smt,
                "Requested cores would mix CPU core types");
        const DWORD_PTR bit = cores[i].mask & (~cores[i].mask + 1);
        masks.push_back(bit);
        process_mask |= bit;
        std::cout << "core=" << i << " logical_cpu=" << std::countr_zero(bit)
                  << " physical_core_mask=0x" << std::hex << cores[i].mask
                  << std::dec << " efficiency_class=" << cores[i].efficiency
                  << " smt_capable=" << cores[i].smt << '\n';
    }
    require(SetProcessAffinityMask(GetCurrentProcess(), process_mask),
            "SetProcessAffinityMask failed");
    omp_set_dynamic(0);
    omp_set_num_threads(count);
    int failures = 0, actual = 0;
    std::vector<DWORD> observed(count);
#pragma omp parallel num_threads(count) reduction(+:failures)
    {
        const int id = omp_get_thread_num();
#pragma omp single
        actual = omp_get_num_threads();
        if (!SetThreadAffinityMask(GetCurrentThread(), masks[id])) ++failures;
        GROUP_AFFINITY affinity{};
        if (!GetThreadGroupAffinity(GetCurrentThread(), &affinity)
            || affinity.Mask != masks[id]) ++failures;
        observed[id] = GetCurrentProcessorNumber();
        if (observed[id] != static_cast<DWORD>(std::countr_zero(masks[id]))) ++failures;
    }
    require(failures == 0 && actual == count, "Worker affinity/team check failed");
    std::cout << "actual_workers=" << actual << " process_affinity=0x"
              << std::hex << process_mask << std::dec << " simd_width="
              << FloatV::size() << " compiler=" << __VERSION__ << '\n';
    for (int i = 0; i < count; ++i)
        std::cout << "worker=" << i << " observed_cpu=" << observed[i] << '\n';
#else
    (void)count;
    throw std::runtime_error("Fixed-core benchmark requires Windows and OpenMP");
#endif
}

// Bit inspection still detects NaNs/infinities with the project's -ffast-math.
static bool is_finite_bits(double value) {
    return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL)
        != 0x7ff0000000000000ULL;
}

static void validate(const SimulationResult& r, const SimulationResult& reference,
                     int paths) {
    require(r.paths_simulated == paths && !r.truncated, "Path budget/truncation failure");
    require(is_finite_bits(r.price) && is_finite_bits(r.std_error) && is_finite_bits(r.welford_mean)
        && is_finite_bits(r.welford_m2) && is_finite_bits(r.lane_utilisation), "Non-finite result");
    require(r.price >= 0 && r.std_error >= 0 && r.welford_m2 >= 0,
            "Invalid payoff statistics");
    require(r.live_lane_steps > 0 && r.issued_lane_steps >= r.live_lane_steps,
            "Invalid lane counters");
    require(std::abs(r.lane_utilisation
        - double(r.live_lane_steps) / r.issued_lane_steps) < 1e-12,
        "Invalid lane utilisation");
    require(r.price == reference.price && r.std_error == reference.std_error
        && r.welford_mean == reference.welford_mean
        && r.welford_m2 == reference.welford_m2
        && r.live_lane_steps == reference.live_lane_steps
        && r.issued_lane_steps == reference.issued_lane_steps,
        "Fixed-input result changed across requests");
}

static double percentile(const std::vector<double>& sorted, double p) {
    const auto rank = static_cast<std::size_t>(std::ceil(p * sorted.size()));
    return sorted[std::max<std::size_t>(1, rank) - 1];
}

template <typename Run>
static void measure(const char* name, Run run, int paths, int cores,
                    double seconds, const std::string& prefix, std::ofstream& summary) {
    const auto reference = run();
    const auto check = [&](const auto& results) {
        require(results.size() == reference.size(), "Quote count changed");
        for (std::size_t i = 0; i < results.size(); ++i)
            validate(results[i], reference[i], paths);
    };
    check(reference);
    const auto warmup = Clock::now();
    do { check(run()); }
    while (std::chrono::duration<double>(Clock::now() - warmup).count() < 3.0);

    struct Sample { double elapsed_s; double latency_ms; };
    std::vector<Sample> samples;
    samples.reserve(100'000);
    const auto start = Clock::now();
    double elapsed = 0;
    do {
        const auto before = Clock::now();
        const auto result = run();
        const auto after = Clock::now();
        elapsed = std::chrono::duration<double>(after - start).count();
        samples.push_back({elapsed,
            std::chrono::duration<double, std::milli>(after - before).count()});
        check(result); // Validation and recording are outside the latency interval.
    } while (elapsed < seconds);

    std::ofstream raw(prefix + "_" + name + ".csv");
    require(bool(raw), "Cannot open raw latency CSV");
    raw << "request,elapsed_s,latency_ms\n" << std::setprecision(12);
    std::vector<double> latencies;
    latencies.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        raw << i + 1 << ',' << samples[i].elapsed_s << ',' << samples[i].latency_ms << '\n';
        latencies.push_back(samples[i].latency_ms);
    }
    require(bool(raw), "Cannot write raw latency CSV");
    const double mean = std::accumulate(latencies.begin(), latencies.end(), 0.0)
                        / latencies.size();
    std::sort(latencies.begin(), latencies.end());
    std::cout << std::setprecision(9) << name << " seconds=" << elapsed
              << " requests=" << samples.size() << " mean_ms=" << mean
              << " p50_ms=" << percentile(latencies, .50)
              << " p95_ms=" << percentile(latencies, .95)
              << " p99_ms=" << percentile(latencies, .99)
              << " max_ms=" << latencies.back()
              << " requests_per_s=" << samples.size() / elapsed << '\n';
    summary << std::setprecision(12) << name << ',' << cores << ',' << paths
            << ",252," << reference.size() << ',' << elapsed << ',' << samples.size()
            << ',' << mean << ',' << percentile(latencies, .50)
            << ',' << percentile(latencies, .95) << ',' << percentile(latencies, .99)
            << ',' << latencies.back() << ',' << samples.size() / elapsed << '\n';
    summary.flush();
    require(bool(summary), "Cannot write summary CSV");
    for (std::size_t i = 0; i < reference.size(); ++i)
        std::cout << "  quote=" << i << " price=" << reference[i].price
                  << " stderr=" << reference[i].std_error
                  << " utilisation=" << reference[i].lane_utilisation << '\n';
    for (int window = 0; window * 10 < seconds; ++window) {
        double sum = 0;
        std::size_t count = 0;
        for (const auto& sample : samples) {
            if (sample.elapsed_s >= window * 10 && sample.elapsed_s < (window + 1) * 10) {
                sum += sample.latency_ms;
                ++count;
            }
        }
        if (count) std::cout << "  window_s=" << window * 10 << ".." << (window + 1) * 10
                             << " mean_ms=" << sum / count << " requests=" << count << '\n';
    }
    std::cout << std::flush;
}

int main(int argc, char** argv) try {
    require(argc == 5, "Usage: benchmark_sustained cores seconds output_prefix single|all");
    const int cores = std::stoi(argv[1]);
    const double seconds = std::stod(argv[2]);
    const std::string prefix = argv[3], mode = argv[4];
    require(cores > 0 && is_finite_bits(seconds) && seconds > 0, "Invalid cores or duration");
    require(mode == "single" || mode == "all", "Mode must be single or all");
    pin_workers(cores);
    std::ofstream summary(prefix + "_summary.csv");
    require(bool(summary), "Cannot open summary CSV; output directory must exist");
    summary << "scenario,cores,paths,steps,quotes,seconds,requests,mean_ms,p50_ms,p95_ms,p99_ms,max_ms,requests_per_s\n";
    const SimConfig config{.n_paths = 100'003, .n_steps = 252, .n_threads = cores};
    const models::GBM model{.volatility = .20f};
    std::cout << "paths=" << config.n_paths << " steps=252 S=100 K=100 T=1 r=0.05 q=0 sigma=0.2"
              << " warmup_s=3 per_scenario_s=" << seconds
              << " request_concurrency=1 fixed_seed=42\n" << std::flush;
    measure("discrete_down95", [&] {
        return std::array{price(model, barriers::DownAndOut{.level = 95.0f},
                                payoffs::Call{}, config)};
    }, config.n_paths, cores, seconds, prefix, summary);
    measure("bridge_down85", [&] {
        return std::array{price(model, barriers::DownAndOutBridge{.level = 85.0f, .vol = .20f},
                                payoffs::Call{}, config)};
    }, config.n_paths, cores, seconds, prefix, summary);
    if (mode == "all") {
        const std::array quotes{
            BatchQuote{.barrier = 70.f, .strike = 90.f},
            BatchQuote{.barrier = 70.f, .strike = 100.f},
            BatchQuote{.barrier = 75.f, .strike = 90.f},
            BatchQuote{.barrier = 75.f, .strike = 100.f},
            BatchQuote{.barrier = 80.f, .strike = 90.f},
            BatchQuote{.barrier = 80.f, .strike = 100.f},
            BatchQuote{.barrier = 85.f, .strike = 90.f},
            BatchQuote{.barrier = 85.f, .strike = 100.f}};
        measure("batch8", [&] { return price_batch(model, quotes, config).quotes; },
                config.n_paths, cores, seconds, prefix, summary);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return 1;
}
