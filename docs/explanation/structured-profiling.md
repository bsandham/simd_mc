# Structured and barrier profiling baseline

Measurements below are from baseline commit `5c8b789e4323b158cc4864cb20433e8554ef672f`, on an Intel Core i5-13420H under WSL, GCC 14.2.0, AVX2 (8 float lanes), one worker pinned to logical CPU 0. The baseline is a clean `git archive` snapshot. The structured products use two assets, 0.5 correlation, 20% volatility, 5% rate, seed 42, eight quotes, and either a single maturity (rainbow) or four observation dates (Phoenix). Each profile prices 100,000 paths three times. The barrier cases use 20,000 paths, 252 steps and one worker; the single down-and-out call has barrier 80 and strike 100, and the batch has eight quotes with barriers 70, 75, 80 and 85, each paired with strikes 90 and 100. These legacy barrier cases predate the structured changes and are audit observations, not a measurement of their effects.

Callgrind 3.22.0 counts guest instructions (Ir), including startup; this is not wall time, cycles, or latency. It does not capture kernel work. Optimisation inlines functions heavily, and debug information can assign instructions to neighboring source lines or standard-library headers, so line totals are approximate and should not be added to inclusive caller totals. In particular the GBM, RNG and SIMD operations are largely inlined into the worker; source attribution cannot separate their elapsed time. Single-worker measurements cannot characterise parallel scheduling or scaling.

| Case | Instructions | Selected source attribution |
| --- | ---: | --- |
| Rainbow 8 | 321,574,344 | Moment mean update 38.4M (11.9%), m2 update 24.0M (7.5%); finite/range checks also prominent. |
| Phoenix 8 | 1,244,744,869 | `finite_float` subnormal expression 156.5M (12.6%); ratio check line 115.3M (9.3%); float-range upper bound 104.3M (8.4%); moment mean update 43.4M (3.5%). |
| Single down-and-out | 167,967,715 | AVX2 compaction symbol 2.05M (1.22%); refill header 1.55M (0.92%). |
| Barrier batch 8 | 152,826,164 | Scalar mean update 0.80M (0.52%), m2 update 0.48M (0.31%), delta 0.32M (0.21%), payoff option conditional 0.38M (0.25%). |

With the structured working-tree changes, the same Callgrind workloads counted 111,010,084 Ir for rainbow (65.5% fewer) and 628,908,662 for Phoenix (49.5% fewer). The three-run sums of the first quote were 46.706169560905 before and after for rainbow, and 304.394063907051 before versus 304.394063905106 after for Phoenix. These are instruction-count observations, not performance guarantees. In the updated profile, vector comparisons, mask operations and the inlined `invalid_range` checks remain visible; line attribution cannot uniquely split them from the SIMD implementation.

The barrier totals describe different products and are not a speedup comparison. For structured products the explicitly named aligned allocation, alignment and free symbols account for approximately 1.3% of rainbow and 1.0% of Phoenix instructions, excluding unidentified libc internals and inline allocation bookkeeping. The outlined OpenMP worker contains most instructions; this does not imply scheduling overhead. A single-worker run does not isolate scheduler costs.

The structured SIMD loop uses masks for lane validation and packed doubles for per-lane moments. The final cross-group merge, curve and schedule setup, and historical fixing replay run outside the path loop. The general double-precision engine also covers custom products and heterogeneous schedules. The barrier profiles here predate packed terminal payoffs in `price_batch` and the SSE2 numeric compaction shuffles. [Current structured dispatch and numeric scope](vectorised-structured.md)

## Reproduction

The following temporary drivers isolate each profile. Save the first as `/tmp/simd_profile_cases.cpp` and the second as `/tmp/simd_profile_barriers.cpp`. Each case reports a price-derived value so the calls remain observable. The drivers intentionally keep construction and runtime startup inside the profile.

```cpp
#include <simd_mc/simd_mc.hpp>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace simd_mc::structured;
int main(int argc,char**argv) {
 if(argc!=4) return 1;
 size_t paths=std::strtoull(argv[2],nullptr,10); int repeats=std::atoi(argv[3]);
 Market m{{100,100},{0.2,0.2},{0,0},{{1,0.5},{0.5,1}},0.05};
 std::vector<RainbowTerms> r; std::vector<PhoenixTerms> p;
 for(int i=0;i<8;i++) {
 r.push_back({.reference_spots={100,100},.maturity=1,.payment_time=1,.strike=1.0+0.01*i,.notional=100,.best_of=true,.is_call=true});
 p.push_back({.reference_spots={100,100},.observation_times={0.25,0.5,0.75,1},.payment_times={0.25,0.5,0.75,1},.coupon_barriers={0.7,0.7,0.7,0.7},.coupon_rates={0.02,0.02,0.02,0.02},.autocall_barriers={1.0+0.01*i,1.0+0.01*i,1.0+0.01*i,1.0+0.01*i},.notional=100,.downside_barrier=0.6,.memory=true});
 }
 double sum=0;
 for(int i=0;i<repeats;i++) { auto q=std::strcmp(argv[1],"rainbow")==0 ? simd::price_rainbow(m,r,paths,42,1) : simd::price_phoenix(m,p,paths,42,1); sum+=q[0].mean; }
 std::printf("%s %zu %d %.12f\n",argv[1],paths,repeats,sum);
}
```

```cpp
#include <simd_mc/simd_mc.hpp>
#include <array>
#include <cstdio>
#include <cstring>
using namespace simd_mc;
int main(int argc, char**argv) {
 if(argc!=2) return 1;
 SimConfig config{.n_paths=20000,.n_steps=252,.n_threads=1};
 models::GBM model{.volatility=.20f};
 if(std::strcmp(argv[1],"single")==0) {
  auto r=price(model,barriers::DownAndOut{.level=80.f},payoffs::Call{.strike=100.f},config); std::printf("%.9f\n",r.price);
 } else {
  constexpr std::array q{BatchQuote{.barrier=70.f,.strike=90.f},BatchQuote{.barrier=70.f,.strike=100.f},BatchQuote{.barrier=75.f,.strike=90.f},BatchQuote{.barrier=75.f,.strike=100.f},BatchQuote{.barrier=80.f,.strike=90.f},BatchQuote{.barrier=80.f,.strike=100.f},BatchQuote{.barrier=85.f,.strike=90.f},BatchQuote{.barrier=85.f,.strike=100.f}};
  auto r=price_batch(model,q,config); std::printf("%.9f\n",r.quotes[0].price);
 }
}
```

Create an immutable baseline snapshot, build with the same optimisation flags and debug line information, then record separate profiles:

```sh
mkdir -p /tmp/simd_profile_head
git archive 5c8b789e4323b158cc4864cb20433e8554ef672f | tar -x -C /tmp/simd_profile_head
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -g -I/tmp/simd_profile_head/src /tmp/simd_profile_cases.cpp -o /tmp/simd_callgrind_cases
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -g -I/tmp/simd_profile_head/src /tmp/simd_profile_barriers.cpp -o /tmp/simd_callgrind_barriers
taskset -c 0 valgrind --tool=callgrind --callgrind-out-file=/tmp/rainbow.cg /tmp/simd_callgrind_cases rainbow 100000 3
taskset -c 0 valgrind --tool=callgrind --callgrind-out-file=/tmp/phoenix.cg /tmp/simd_callgrind_cases phoenix 100000 3
taskset -c 0 valgrind --tool=callgrind --callgrind-out-file=/tmp/single.cg /tmp/simd_callgrind_barriers single
taskset -c 0 valgrind --tool=callgrind --callgrind-out-file=/tmp/batch.cg /tmp/simd_callgrind_barriers batch
callgrind_annotate --inclusive=no --auto=yes /tmp/rainbow.cg > /tmp/rainbow.txt
callgrind_annotate --inclusive=no --auto=yes /tmp/phoenix.cg > /tmp/phoenix.txt
callgrind_annotate --inclusive=no --auto=yes /tmp/single.cg > /tmp/single.txt
callgrind_annotate --inclusive=no --auto=yes /tmp/batch.cg > /tmp/batch.txt
```

The actual run used an extracted Valgrind 3.22.0 binary with `VALGRIND_LIB` set to its matching `libexec/valgrind` directory. Profiling an updated tree uses the same commands with `-Isrc -Ibuild/_deps/simd_mc_sobol-src/src` in place of the baseline include path. Native timings must use a separately compiled binary without Callgrind and should be run when the machine is idle; Valgrind timings are not native timings.

## Native elapsed time

A separate uninstrumented process timing on the same machine used 100,000 paths × 20 prices per process, pinned to CPU 0 with one pricing worker. The first pair was discarded as warm-up, then five pairs alternated baseline-first and updated-first; each figure is the median of five elapsed process times, including process startup and output. Rainbow was 0.268050 s baseline and 0.069152 s updated (3.88×); Phoenix was 0.788451 s baseline and 0.339415 s updated (2.32×). This is one local run and is sensitive to frequency, system activity and process overhead. The binaries were compiled from the same source and options, differing only in the included snapshot:

```sh
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -I/tmp/simd_profile_head/src /tmp/simd_profile_cases.cpp -o /tmp/simd_baseline_head_cases
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src /tmp/simd_profile_cases.cpp -o /tmp/simd_native_final
python3 - <<'PYTIME'
import statistics
import subprocess
import time

bins = ['/tmp/simd_baseline_head_cases', '/tmp/simd_native_final']
for case in ['rainbow', 'phoenix']:
    samples = {binary: [] for binary in bins}
    for iteration in range(6):
        for binary in (bins if iteration % 2 == 0 else bins[::-1]):
            start = time.perf_counter()
            subprocess.run(['taskset', '-c', '0', binary, case, '100000', '20'],
                           check=True, stdout=subprocess.DEVNULL)
            elapsed = time.perf_counter() - start
            if iteration:
                samples[binary].append(elapsed)
    for binary in bins:
        print(case, binary, statistics.median(samples[binary]))
PYTIME
```

## Incremental lane-merge measurement

A later comparison isolated the lane-merge change against a copy of the immediately preceding **working tree**, including its uncommitted SIMD improvements. On the same i5-13420H, GCC 14.2.0 with `-O3 -march=native -ffast-math -fopenmp`, 21 alternating samples followed one warm-up pair. Timings below are milliseconds for the stated batch of prices; p95 is the nearest-rank sample, so its estimate is coarse. One-worker processes were pinned to CPU 0; four-worker processes were restricted to CPUs 0–3. These are local observations, not guarantees.

| Workload | Workers | Prices per sample | Before p50 / p95 | After p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Rainbow, 8 quotes, 100,000 paths | 1 | 5 | 18.13 / 19.44 | 15.95 / 17.22 |
| Phoenix, 8 quotes, 100,000 paths | 1 | 5 | 74.76 / 78.58 | 74.25 / 84.38 |
| Rainbow, 64 quotes, 200,000 paths | 1 | 2 | 77.93 / 83.90 | 70.04 / 72.11 |
| Phoenix, 64 quotes, 200,000 paths | 1 | 2 | 381.38 / 388.52 | 374.56 / 381.60 |
| Rainbow, 8 quotes, 100,000 paths | 4 | 5 | 6.67 / 7.05 | 6.31 / 6.79 |
| Phoenix, 8 quotes, 100,000 paths | 4 | 5 | 29.79 / 33.31 | 29.76 / 33.31 |

An isolated fixture performing 3,072,000 lane reductions **and cross-group merges** measured p50/p95 147.29/150.37 ms before and 20.79/24.09 ms after. It repeatedly merges into a nonempty accumulator, unlike the production lane-to-empty-group call, so it is a microbenchmark rather than a prediction of end-to-end speedup. The Phoenix timings show no clear improvement for the 8-quote case.

For eight quotes, both products, seeds 42 and 1234567, workers 1 and 4, and path counts 2, 7, 8, 9, 255, 256, 257 and 100,000, the largest absolute changes in mean, standard error, paired difference and paired standard error were respectively 3.56e-15, 8.89e-16, 5.56e-17 and 1.39e-17. These comparisons do not establish an error bound for all inputs. The reduction order changed, so exact equality with the previous implementation is not promised.

The isolated fixture used this loop after preparing 1,024 `VectorMoments` values with `mean = DoubleV(i * .001 + 1)` and `m2 = DoubleV(i * .02 + 3)`; the resulting mean and m2 were printed to retain the computation:

```cpp
using namespace simd_mc::structured::simd::detail_simd;
using simd_mc::structured::detail::Moments;
std::vector<VectorMoments> v(1024);
for (size_t i = 0; i < v.size(); ++i) {
    v[i].mean = DoubleV(double(i) * .001 + 1);
    v[i].m2 = DoubleV(double(i) * .02 + 3);
}
Moments result;
for (int r = 0; r < 3000; ++r)
    for (size_t i = 0; i < v.size(); ++i)
        v[i].merge_into(result, 32, i % 9);
std::printf("%.17Lg %.17Lg\n", result.mean, result.m2);
```

Compile a driver containing that loop against each saved source snapshot using `g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -I<snapshot>/src driver.cpp -o driver` and run it with `taskset -c 0 ./driver`. The pricing measurements used the market and four-date Phoenix schedule above, with strike and autocall barrier incremented by 0.001 per quote. They time only pricing calls using `std::chrono::steady_clock`, excluding process startup and output; alternate executable order to reduce drift.
