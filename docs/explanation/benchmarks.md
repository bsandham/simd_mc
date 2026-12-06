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
  implementation, and none against a GPU. Absent, not won.
- No tail-latency distribution beyond the p95 above — the sustained harness keeps
  only mean and p95.
- No measurement of the portable compaction fallback on hardware without
  `VCOMPRESSPS`; the AVX-512 path is the one the tables exercise.
