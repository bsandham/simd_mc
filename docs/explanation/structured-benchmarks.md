# Structured-product benchmark

These are local measurements, not a performance guarantee. They cover two-asset
GBM with spots and references 100, volatilities 20%, zero dividends, correlation
0.5 and continuously compounded rate 5%. Each run uses 100,000 paths, seed 42,
one CPU worker, one warm-up and 30 measured requests. p50 is the median; p95 is
the nearest-rank 95th percentile. Requests include pricing setup and results,
but exclude compilation and process startup. Times are wall-clock milliseconds.
The WSL virtual machine and host were not isolated; CPU contention and frequency
changes make the timing distribution noisy.

The rainbow pays `max(max(S1/100,S2/100)-K,0)*100` at year 1, with K from
1.00 through 1.07. The Phoenix observes and pays at 0.25, 0.5, 0.75 and 1 year:
2% coupon per date, 70% worst-of coupon barrier, coupon memory, autocall at
100% through 107% (one level per term sheet), 60% final downside barrier, and
100 notional. An autocall returns principal; without a call, final principal is
100 unless the worst performance is below 60%, when it is 100 times that
performance. The eight sheets share all model inputs and observation dates.

The separate calls use the same seed and paths as the shared call. Thus each
quote's result is pathwise identical in this particular comparison; it is not
an independent accuracy test. The shared result also reports the estimated
standard error of each pathwise price difference from quote 0. The comparison
only applies to compatible sheets; different grids can change random draws.
A vectorised path for the same sheets is described in [vectorised structured
pricing](vectorised-structured.md); it is the fast path, this document remains
the scalar reference measurement.

## Results on this machine

Measured on 2026-11-29 with GCC 13.3.0, `-O3 -march=native -ffast-math
-fopenmp`, in WSL2 on a virtualized Intel Core i5-13420H (12 visible logical
CPUs, AVX2 available). The structured engine was requested to use one worker;
its path evolution is scalar, so AVX2 availability does not imply this workload
uses SIMD. No NVIDIA tooling or GPU device was visible. QuantLib is the 1.44
Python wheel; its compiler flags are not established here.

| Product | Sheets | Mode | p50 ms | p95 ms |
|:--|--:|:--|--:|--:|
| Rainbow | 1 | shared | 8.95 | 16.04 |
| Rainbow | 1 | separate | 9.96 | 15.73 |
| Rainbow | 8 | shared | 31.28 | 40.68 |
| Rainbow | 8 | separate | 86.48 | 107.94 |
| Phoenix | 1 | shared | 23.98 | 29.39 |
| Phoenix | 1 | separate | 25.66 | 29.34 |
| Phoenix | 8 | shared | 78.30 | 90.87 |
| Phoenix | 8 | separate | 229.82 | 287.83 |
| QuantLib rainbow | 1 | separate | 54.30 | 66.56 |
| QuantLib rainbow | 8 | separate | 440.97 | 599.34 |
| QuantLib Stulz analytical | 1 | separate | 0.085 | 0.176 |
| QuantLib Stulz analytical | 8 | separate | 0.336 | 0.547 |

At eight sheets, the observed median shared/separate ratios were 2.77x for
rainbow and 2.94x for Phoenix. The shared and separate per-sheet estimates
matched to the printed nine decimals. For example, the first rainbow was
15.60394 ± 0.05327 standard error and the eighth was 11.20660 ± 0.04735;
the paired eighth-minus-first difference was -4.39734 ± 0.00946. The first
Phoenix was 101.46545 ± 0.01160 and the eighth was 101.95330 ± 0.01185;
the paired difference was 0.48785 ± 0.00325. These are one-standard-error
figures, not confidence intervals.

QuantLib estimated the first rainbow at 15.47899 ± 0.05326 and the eighth at
11.10864 ± 0.04731. Their deviations from this engine are 1.66 and 1.46
combined standard errors, respectively, treating the runs as independent.
This is a useful spot check, not proof of correctness or a test across seeds.
QuantLib’s Stulz analytical engine gives 15.51853 and 11.14120 for the same
two strikes; the structured estimates differ by 1.60 and 1.38 of their own
standard errors. For this supported two-asset European payoff under the same
model, the analytical engine avoids sampling error and is substantially faster;
it does not price the Phoenix contract or arbitrary path-dependent products. A separate
[FinancePy comparison](financepy-benchmark.md) checks the same reference using
independent quadrature and a continuous-rate adapter; its unadjusted analytical
curve uses a different effective rate.

## Independent library

QuantLib 1.44's `MCEuropeanBasketEngine` prices the same best-of call, with
one time step, pseudorandom draws, 100,000 paths and seed 42. Its normal generator
is different, so the same seed does not imply paired paths. QuantLib executes
eight separate prices, not a shared-path batch. Both include setup; the QuantLib
measurement includes Python wrapper overhead. This is a comparison of specific
implementations, not a general library ranking. Neither implementation uses a
GPU. ORE 1.8.17.0 was installed and imported, but no equivalent Phoenix script
was validated; there is no ORE timing or accuracy result here. ORE supports
[scripted trades](https://opensourcerisk.org/documentation/), but an existing
autocallable example has different terms and is not a valid comparison. A separate
[independent numerical Phoenix reference](phoenix-reference.md) checks that payoff.

## Reproduce

Run the commands sequentially on an otherwise idle machine. The Python package
is the official QuantLib distribution; the scripts do not require NumPy.

```sh
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/structured_benchmark.cpp -o /tmp/structured_benchmark
/tmp/structured_benchmark 100000 30
python -m pip install QuantLib==1.44
python benchmarks/quantlib_rainbow.py 100000 30
```

Both programs output CSV with each quote's mean and Monte Carlo standard error;
the shared engine output additionally gives paired differences and their
standard errors. The Stulz rows report zero standard error because the method is
analytical, not because every source of numerical error is zero. Each measured repetition uses the same seed: repetitions
measure latency, not sampling variability. Change the seed in both scripts for
an independent statistical trial.

## Compact Phoenix paths

The opt-in compact engine packs surviving paths between observations, removing
each path once all quotes on that path have terminated. The standard fixed kernel can still evolve every date for
a SIMD block even after all its paths have terminated. Compaction adds overhead and its effect depends on the workload. The standard
route remains a useful baseline for sheets with a long-lived quote.

Measured locally with GCC 14.2.0, `-O3 -march=native -ffast-math -fopenmp`,
AVX2 (8 float lanes), on an Intel Core i5-13420H, pinned to logical CPU 0 under
WSL; one worker, 100,000 paths, seed 42, one warm-up per engine and median of 15
timings. The engines alternate measurement order on each repetition.
The host was not isolated. Both methods include setup and report the same
statistics, but use different random streams. The full/compact ratio describes
this workload and machine, not a general speed guarantee.

The common market and Phoenix terms are those described above, except the
single early-exit case has a 90% autocall barrier at each observation; the
no-exit case disables autocall at every observation. The sheet has eight quotes:
seven with autocall levels 95% to 107% in 2% increments, and an eighth with
autocall disabled, so every path remains active until maturity for that quote.

| Case | Sheets | Full median ms | Compact median ms | Full / compact |
|:--|--:|--:|--:|--:|
| Mixed early exit | 1 | 6.603 | 3.218 | 2.052 |
| Autocall disabled | 1 | 8.024 | 7.549 | 1.063 |
| Sheet with a non-calling quote | 8 | 29.517 | 30.787 | 0.959 |

First quote estimates (mean ± standard error) were 100.793300 ± 0.009838
and 100.790631 ± 0.009969 for early exit; 102.470997 ± 0.011693 and
102.454239 ± 0.011992 for no exit; and 101.079270 ± 0.011012 and
101.076584 ± 0.011216 for the sheet, full and compact respectively. The harness
checks all quotes within five combined standard errors. This is a statistical
sanity check on one seed, not a proof of correctness.

```sh
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/benchmark_phoenix_compact.cpp -o /tmp/phoenix_compact
taskset -c 0 /tmp/phoenix_compact 100000 15
```

Select an allowed logical CPU on the machine used for reproduction. Based on
these measurements, consider compact pricing for sheets that terminate early
and benchmark the actual workload; use the standard route as a baseline for
sheets with little early termination or a quote that keeps every path live.

### Scheduled call premiums and buffered maturity principal

On the same machine, a separate run on 2026-12-07 used GCC 14.2.0 with
`-O3 -mavx2 -mfma -ffast-math -fopenmp`, pinned to logical CPU 0. Each
engine used one worker, 100,000 paths and seed 42; timings are medians of 15
alternating runs after one warm-up. These measurements include pricing setup.
The host was not isolated. Both scenarios use the market, observation dates,
coupons and memory described above, with call premiums of 1%, 2%, 3% and 4%
of notional on successive dates. The callable scenario has a 95% call barrier;
the other disables calls. If the note survives, principal is
`100 * max(0, 1 - 2 * max(0.9 - worst, 0))` at maturity.

| Scenario | Fixed ms | Compact ms | Fixed mean ± SE | Compact mean ± SE |
|:--|--:|--:|--:|--:|
| Callable | 5.127 | 3.489 | 97.672584 ± 0.038312 | 97.562393 ± 0.038629 |
| No call | 5.130 | 5.979 | 95.216163 ± 0.043144 | 95.149166 ± 0.043458 |

QuantLib 1.33 generated correlated GBM paths for an independent scalar payoff
implementation, with 100,000 paths and seed 42. It generates all four dates
for every path, including called paths. The native C++ executable was compiled
with GCC 14.2.0 and `-O3 -march=native -ffast-math` and linked to an external
prebuilt distribution library. It used one warm-up and 15 measured runs per
scenario on CPU 0; timings include setup. The library was built separately,
with its own compiler and optimization settings. The implementations use
different random streams, and estimates are compared statistically.

| Scenario | QuantLib median ms | QuantLib mean ± SE |
|:--|--:|--:|
| Callable | 193.123 | 97.629700 ± 0.038315 |
| No call | 194.582 | 95.217565 ± 0.043032 |

The fixed and compact estimates are within 1.3 combined standard errors of the
corresponding QuantLib-path estimate. To reproduce the native timings and
estimates, install the QuantLib development headers and library, then run:

```sh
g++-14 -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/benchmark_phoenix_compact.cpp -o /tmp/phoenix_compact
taskset -c 0 /tmp/phoenix_compact 100000 15
g++-14 -std=c++23 -O3 -march=native -ffast-math benchmarks/quantlib_autocall.cpp -lQuantLib -o /tmp/quantlib_autocall
taskset -c 0 /tmp/quantlib_autocall 100000 15
```

## Skipping finished quotes

The fixed-width kernel retires a quote in a block once every valid lane of that
quote has called or matured, skips that quote's later observations, and stops
evolving the block once every quote is retired. Product code can reuse the same
[block termination helper](../how-to/add-a-model-or-payoff.md#skip-finished-structured-product-quotes).

Measured on 2026-12-10 with GCC 14.2.0, `-O3 -mavx2 -mfma -ffast-math
-fopenmp`, on an Intel Core i5-13420H under WSL, pinned to logical CPU 0 with one
worker, 100,000 paths and seed 42. Both binaries were compiled from
`benchmarks/benchmark_phoenix_finished.cpp` against two `src/` revisions: the
parent commit and the change under test. The runner alternates the two binaries
and reports the median of 11 runs, with one warm-up inside each run. The host was
not isolated.

Every case below uses the market, coupon memory, notional and downside barrier
described above, with a 70% coupon barrier and an 8% annual coupon. "Quarterly"
cases observe four times a year, for 20 dates; "monthly" cases observe 12 times a
year, for 60 dates. The eight-sheet cases price eight quotes at once. "No exit"
disables autocall at every observation, "250% call" sets a barrier that almost
never triggers, "premium" adds the scheduled call premiums and buffered maturity
principal described above, and "shared" pairs seven callable quotes with one that
never calls.

| Case | Before ms | After ms | Before / after |
|:--|--:|--:|--:|
| Four quarterly dates, one quote | 5.075 | 4.428 | 1.146 |
| Four quarterly dates, no exit | 4.996 | 5.110 | 0.978 |
| Four quarterly dates, premium | 5.000 | 4.938 | 1.013 |
| Four quarterly dates, premium no exit | 5.008 | 5.167 | 0.969 |
| Eight-sheet, four quarterly dates | 16.293 | 15.577 | 1.046 |
| Eight-sheet, one quote never calls | 15.974 | 15.640 | 1.021 |
| Monthly, 90% call | 73.393 | 8.527 | 8.607 |
| Quarterly, 90% call | 24.394 | 12.637 | 1.930 |
| Monthly, no exit | 71.871 | 74.334 | 0.967 |
| Monthly, 250% call | 72.213 | 74.591 | 0.968 |
| Quarterly, no exit | 24.495 | 24.813 | 0.987 |
| Monthly, shared with a non-calling quote | 223.735 | 148.985 | 1.502 |
| Quarterly, shared with a non-calling quote | 75.129 | 62.926 | 1.194 |

Two different effects produce the gains. Ending a block once its only quote has
called collapses the 60-date monthly schedule to the few dates the paths need
(8.6x). Skipping a quote that has finished, while another quote still needs the
paths, removes one sheet's cashflow work per remaining date and is worth 1.19x to
1.50x on the shared sheets.

Cases whose quotes almost never finish pay for a check that rarely fires; they
were 1% to 3% slower. Repeated runs of one binary on this host spread by up to
about 3%, so differences below 5% are not resolved by this measurement. The rule
that decides whether the feature can apply at all is per product: a block can
only finish early if some quote has an autocall observation before the final
date, and a pricing call with no such observation runs the same loop without
retirement checks.

Both binaries reported bit-identical means, standard errors, paired differences
and paired difference standard errors for every quote in every case. That is
expected rather than incidental: every lane of a retired quote is inactive, so
observations that are now skipped could only have added zero to the accumulated
present value. The runner fails if any statistic differs, so a timing gain cannot
hide a payoff change.

```sh
git worktree add /tmp/phoenix-before HEAD^       # the revision to compare against
g++-14 -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -I/tmp/phoenix-before/src \
    benchmarks/benchmark_phoenix_finished.cpp -o /tmp/pf-before
g++-14 -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src \
    benchmarks/benchmark_phoenix_finished.cpp -o /tmp/pf-after
python3 benchmarks/compare_phoenix_finished.py /tmp/pf-before /tmp/pf-after 0 100000 11
```
