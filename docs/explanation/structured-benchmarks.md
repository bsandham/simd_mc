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
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc benchmarks/structured_benchmark.cpp -o /tmp/structured_benchmark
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
