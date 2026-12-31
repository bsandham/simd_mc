# Benchmark results

All numbers below come from the binaries in this repository. They are workload
measurements on specific hardware, not guarantees — see
[Run the benchmarks](../how-to/run-the-benchmarks.md) to reproduce them and
report the same metadata when you quote them.

## Headline (current build)

GCC 16.1 / AVX2 on an Intel i5-14600KF, 100,000 paths per quote, 252 steps:

| Workload | Time | Comparison |
|:--|:--|:--|
| Eight compatible discrete quotes, one shared-path batch | 76.4 ms | 694.5 ms as eight separate one-thread prices — **9.1x** |
| One down-and-out quote, 200k paths, 1 thread | 82.5 ms | — |
| Same quote, 20 threads | 8.7 ms | 9.4x from threading |

Median of three runs. The shared-path win scales with how many quotes share a
monitoring grid; a single quote gets none of it.

## Quick Bench on v0.6.0

These runs use the [three interactive workloads](https://github.com/bsandham/simd_mc#interactive-benchmarks)
from [simd_mc v0.6.0](https://github.com/bsandham/simd_mc/releases/tag/v0.6.0).
The barrier and batch cases use 8,192 paths and 252 steps. Phoenix uses
32,768 paths and four observations. All cases use one worker.

Local timings are the median CPU time from seven runs pinned to one logical CPU
on an Intel Core i5-14600KF under WSL2. Both environments use GCC 14.2,
Google Benchmark 1.6.2, and `-std=c++23 -O3 -mavx2 -mfma`. The release
and the newer comparison builds also use `-fopenmp`. Hosted ratios use median
CPU times from three repetitions on Compiler Explorer's Intel Xeon 6975P-C.
The old charts pin simd_mc `f5a25de` and Sobol `e5c44e4`. The new ones pin
simd_mc `v0.6.0` and Sobol `v0.5.0`.

Each ratio is the reference CPU time divided by the alternative CPU time.
Values above 1 mean the alternative is faster. The reference is fixed lanes
for barrier and Phoenix, and separate quotes for shared paths.

| Quick Bench | Input | v0.6.0 reference ms, local | v0.6.0 alternative ms, local | Old ratio, local | v0.6.0 ratio, local | Old ratio, hosted | v0.6.0 ratio, hosted |
|:--|--:|--:|--:|--:|--:|--:|--:|
| [Barrier compaction](https://godbolt.org/z/e8eq14bfY) | 50 | 1.613 | 1.906 | 0.82× | 0.85× | 0.77× | 0.81× |
| [Barrier compaction](https://godbolt.org/z/e8eq14bfY) | 85 | 1.606 | 1.968 | 0.81× | 0.82× | 0.76× | 0.80× |
| [Barrier compaction](https://godbolt.org/z/e8eq14bfY) | 98 | 1.500 | 0.879 | 1.68× | 1.71× | 1.65× | 1.69× |
| [Shared paths](https://godbolt.org/z/v684a7eP3) | 1 | 1.573 | 1.585 | 1.01× | 0.99× | 0.98× | 1.00× |
| [Shared paths](https://godbolt.org/z/v684a7eP3) | 4 | 6.351 | 1.596 | 3.96× | 3.98× | 3.97× | 3.96× |
| [Shared paths](https://godbolt.org/z/v684a7eP3) | 8 | 12.634 | 1.622 | 7.82× | 7.79× | 7.91× | 7.90× |
| [Phoenix compaction](https://godbolt.org/z/hEh6e54WP) | 0 | 0.823 | 0.878 | 0.86× | 0.94× | 0.95× | 1.01× |
| [Phoenix compaction](https://godbolt.org/z/hEh6e54WP) | 90 | 0.756 | 0.427 | 1.60× | 1.77× | 1.86× | 2.00× |
| [Phoenix compaction](https://godbolt.org/z/hEh6e54WP) | 110 | 0.836 | 0.943 | 0.83× | 0.89× | 0.97× | 1.00× |

The release and the [Sobol 0.5 integration branch](https://github.com/bsandham/simd_mc/tree/81a97ed452818bd18219d095c2df9c8cf1a5a224)
are within 3% on all 18 local cases. Against the older chart snapshot,
compact Phoenix takes about 7–10% less CPU time locally across the three
autocall levels. The tested charts use AVX2. AVX-512 changes are outside
these timings.

## Compact barrier batches

On an Intel i5-13420H (Linux, GCC 14.2, `-O3 -mavx2 -mfma -ffast-math
-fopenmp`), the following single-worker run used CPU 0, 100,000 paths, 252
steps and eight down-and-out calls. Times are medians of nine runs after
warmup, alternating order. The near barriers range from 98 to 96.25, the remote
barriers from 50 to 57, and the mixed barriers from 85 to 95.5. Initial spot is
100, volatility 0.2, rate 0.05 and maturity one year. Strikes run from 90 to 104.

| Sheet | Fixed ms | Compact ms | Fixed / compact | Fixed / compact utilisation | Fixed / compact issued lane-steps | Fixed / compact live lane-steps |
|:--|--:|--:|--:|:--|:--|:--|
| Near | 103.612 | 44.975 | 2.30 | 36.34% / 99.94% | 23,546,624 / 8,563,984 | 8,555,863 / 8,559,238 |
| Remote | 115.369 | 118.992 | 0.97 | 100.00% / 100.00% | 25,200,000 / 25,200,000 | 25,199,388 / 25,199,612 |
| Mixed | 110.974 | 102.243 | 1.09 | 81.83% / 99.98% | 25,198,400 / 20,624,784 | 20,618,679 / 20,621,502 |

For the first quote in each sheet, fixed and compact estimates (standard errors)
were respectively 4.6373 (0.0431) and 4.6434 (0.0429), 16.7350 (0.0552) and
16.7409 (0.0551), and 15.5865 (0.0566) and 15.6167 (0.0565). All 24 quote
estimates differed by less than five times the quadrature sum of their standard
errors. Paths use different random-number assignments, so work and estimates
will differ. These timings are workload and machine dependent; the remote sheet
illustrates the cost when there is little work to eliminate.

Reproduce with `benchmarks/benchmark_batch_compact.cpp`; its header gives the
compile and pinned-run commands, and its CSV reports every quote and work count.

## Sustained latency on fixed cores (Windows, OpenMP)

Windows 11, GCC 16.1.0 (ucrt64), 100,003 paths, 252 steps, `S=K=100`, `T=1`,
`sigma=0.2`, `r=0.05`, one request in flight. Fixed cores are CPU 0, 0+2, and
0+2+4+6, one worker per physical core. Per-request mean latency in milliseconds,
p95 in parentheses.

| Scenario | 1 core | 2 cores | 4 cores |
|:--|:--|:--|:--|
| Discrete down-and-out | 43.5 (48.1) | 21.7 (23.3) | 11.0 (12.1) |
| Bridge-corrected down-and-out | 144.5 (151.9) | 72.2 (78.0) | 36.3 (38.8) |
| Eight-quote shared-path batch | 80.3 (87.6) | 39.6 (43.0) | 20.1 (21.5) |

65 of 66 ten-second windows stayed within 2.4% of their scenario mean, so these
are sustained figures rather than best cases. The exception was the 30–40 s
window of the one-core discrete run (+6.3%), the same minute that carried its
slowest request (105 ms, against 60 ms in that scenario's repeat). Throughput
scales with worker count to within 1%: 2.00–2.03x at two cores, 3.97–4.00x at
four, which puts dispatch and reduction overhead well below the simulation cost.

Repeating a scenario at a fixed core count reproduced both single-quote prices
bit-for-bit and the per-request means to within 0.9%. Across core counts the same
fixed inputs differ by up to 0.7%, because the chunk count (and with it each
chunk's RNG seed) follows the worker count; that spread stays within 1.5 Monte
Carlo standard errors. Latency is a function of the fixed core count, and a single
request keeps its own latency rather than being split across cores.

## Historical results (earlier version and machine)

Kept because they show the shape of the curves; the current build supersedes the
absolute values.

**Environment.** Intel Core i7-14700K, AVX2 8-wide, GCC 13.2 (MSYS2 UCRT64),
`-O3 -march=native -ffast-math -fopenmp`, Windows 11.

### Vanilla convergence (500k paths, no barrier)

| Test | MC price | Black-Scholes | Error |
|:--|:--|:--|:--|
| ATM call (S=K=100) | 10.5122 | 10.4506 | 0.0616 |
| ATM put (S=K=100) | 5.5937 | 5.5735 | 0.0202 |
| ITM call (K=90, vol=30%) | 15.5503 | 15.4860 | 0.0643 |
| OTM call (K=110, vol=30%) | 5.6627 | 5.5871 | 0.0756 |

### Barrier pricing vs continuous-monitoring analytical (500k paths)

| Test | Barrier | MC price | Analytical | Error | Notes |
|:--|:--|:--|:--|:--|:--|
| Far barrier | B=80 | 10.2294 | 10.3513 | 0.1219 | discrete-monitoring bias |
| Medium barrier | B=90 | 9.0579 | 8.6655 | 0.3924 | bias grows as the barrier approaches |

MC prices sit above the continuous-monitoring analytical value. That is expected:
daily monitoring misses between-step crossings, so fewer paths are knocked out
and the price is inflated. The bias scales with barrier proximity as the
Broadie-Glasserman-Kou continuity correction predicts.

### Knock-in parity (500k paths)

| Component | Value |
|:--|:--|
| Vanilla Black-Scholes (exact) | 10.4506 |
| Knock-out MC (B=85) | 10.0780 |
| Knock-in via parity | 0.3725 |
| Knock-in analytical (continuous) | 0.5013 |
| Error | 0.1288 |

The error is inherited entirely from the knock-out leg, which is the point of the
parity estimator.

### Brownian bridge correction (500k paths, B=85)

| Method | Price | Error vs analytical | Improvement |
|:--|:--|:--|:--|
| Hard barrier check | 10.0780 | 0.1288 | — |
| Brownian bridge correction | 9.9634 | 0.0141 | 9.1x |
| Analytical (continuous) | 9.9493 | — | — |

One extra `exp`/`log` per step per lane buys a price within 0.015 of the
continuous-monitoring value.

### Barrier proximity sweep (25k paths)

| Barrier | Price | Std error | Util % | Time (ms) |
|:--|:--|:--|:--|:--|
| 70 | 10.3005 | 0.1464 | 98.4 | 18.7 |
| 75 | 10.5087 | 0.1480 | 97.5 | 17.6 |
| 80 | 10.1785 | 0.1451 | 95.9 | 17.0 |
| 85 | 10.3713 | 0.1503 | 94.7 | 15.5 |
| 90 | 9.2645 | 0.1493 | 93.7 | 14.6 |
| 92 | 8.1027 | 0.1445 | 93.4 | 11.3 |
| 95 | 6.2919 | 0.1346 | 92.5 | 8.0 |
| 97 | 4.3585 | 0.1192 | 91.5 | 5.6 |
| 98 | 3.6266 | 0.1101 | 90.3 | 4.6 |

Price falls monotonically as the barrier approaches spot; run time falls too,
because knocked-out paths are replaced by shorter-lived ones; utilisation stays
above 90% across the sweep.

### Convergence study (down-and-out call, B=90)

| Paths | Price | Std error | Time (ms) |
|:--|:--|:--|:--|
| 10,000 | 10.6634 | 0.7321 | 0.7 |
| 50,000 | 9.4410 | 0.3049 | 3.0 |
| 100,000 | 9.1638 | 0.2114 | 5.9 |
| 500,000 | 9.0579 | 0.0933 | 30.3 |
| 1,000,000 | 8.9712 | 0.0654 | 59.3 |

Standard error halves when paths quadruple — the expected `1/sqrt(N)`. The price
converges toward the continuous-monitoring analytical value of 8.67 from above;
the remaining gap is discrete-monitoring bias, not engine error.

## What the tables do not show

- No throughput comparison against a hand-written AVX2 scalar-and-batch
  implementation.
- No tail-latency distribution beyond the p95 above — the sustained harness keeps
  only mean and p95.
- No controlled comparison across SSE2, AVX2 and AVX-512 compaction kernels.
