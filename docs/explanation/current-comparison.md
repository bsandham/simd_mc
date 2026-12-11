# Current structured pricing comparison

Measured 2026-12-04 on a virtualized Intel Core i5-13420H under WSL, pinned
to logical CPU 0, with one pricing worker. The native harness uses GCC 13.3.0,
`-O3 -mavx2 -mfma -ffast-math -fopenmp`; QuantLib is the 1.44 Python wheel
(its build flags are unknown). Each timed request has 100,000 paths, seed 42,
one warm-up and 30 repetitions. p50 is the median and p95 the nearest-rank
percentile. Times include pricing setup and returned results, and exclude
process startup and compilation. The native input vectors are constructed before
timing; the QuantLib Python function constructs its market, options and engines
inside the timed region. The VM and physical host were not isolated, so CPU
frequency, scheduling and wrapper overhead affect these numbers.

| Product | Sheets | Implementation | p50 ms | p95 ms |
|:--|--:|:--|--:|--:|
| Rainbow | 1 | Scalar shared paths | 6.555 | 6.959 |
| Rainbow | 1 | SIMD shared paths | 2.535 | 3.075 |
| Rainbow | 1 | QuantLib Monte Carlo | 34.198 | 35.395 |
| Rainbow | 1 | QuantLib Stulz analytical | 0.051 | 0.111 |
| Rainbow | 8 | Scalar shared paths | 19.175 | 20.446 |
| Rainbow | 8 | SIMD shared paths | 12.462 | 13.064 |
| Rainbow | 8 | QuantLib Monte Carlo | 273.230 | 282.351 |
| Rainbow | 8 | QuantLib Stulz analytical | 0.097 | 0.142 |
| Phoenix | 1 | Scalar shared paths | 15.850 | 16.433 |
| Phoenix | 1 | SIMD shared paths | 8.873 | 9.319 |
| Phoenix | 8 | Scalar shared paths | 46.495 | 48.090 |
| Phoenix | 8 | SIMD shared paths | 35.638 | 36.425 |

For these requests SIMD's p50 is 2.59x and 1.54x faster than scalar for one
and eight rainbows, and 1.79x and 1.30x for one and eight Phoenix sheets.
QuantLib Monte Carlo's p50 is 13.49x and 21.93x the SIMD rainbow time for one
and eight sheets, respectively. QuantLib prices the eight options separately;
the native batch shares simulated paths. QuantLib is called through Python,
whereas the native benchmark calls C++ directly. The methods and setup differ,
so these ratios describe these specific requests, not a general library ranking.
Stulz is an exact analytical method for this supported European payoff and
avoids Monte Carlo sampling; it is not an equivalent method for the Phoenix.
The independent Python/QuantLib Phoenix reference below is for accuracy, not
a comparable native Phoenix timing.

Both products use two GBM assets with spots and references 100, volatilities
20%, zero dividends, correlation 0.5 and continuously compounded rate 5%.
The rainbow pays `100 * max(max(S1/100,S2/100)-K,0)` at year 1; strikes
are 1.00 through 1.07. The Phoenix observes and pays quarterly, with 2% coupon,
70% worst-of coupon barrier, memory, autocall barriers 100% through 107%,
60% final downside barrier and notional 100. It returns principal on call or,
at maturity, principal unless the worst performance is below 60%, when it
returns notional times that performance.

## Numerical spot checks

Values below are mean ± one estimated standard error. The SIMD and scalar
engines use different random streams, as does QuantLib; seed 42 does not pair
paths across implementations. QuantLib's Stulz values have no Monte Carlo
sampling error. The independent Phoenix reference uses QuantLib's path
generator and a separately implemented Python payoff, not a QuantLib Phoenix
pricing engine.

| Case | SIMD | Scalar | Independent reference |
|:--|:--|:--|:--|
| Rainbow first | 15.56872 ± 0.05338 | 15.60394 ± 0.05327 | QuantLib MC 15.47899 ± 0.05326; Stulz 15.51853 |
| Rainbow eighth | 11.18511 ± 0.04744 | 11.20660 ± 0.04735 | QuantLib MC 11.10864 ± 0.04731; Stulz 11.14120 |
| Phoenix first | 101.46469 ± 0.01163 | 101.46545 ± 0.01160 | QuantLib paths 101.47245 ± 0.01151 |
| Phoenix eighth | 101.95626 ± 0.01178 | 101.95330 ± 0.01185 | QuantLib paths 101.96055 ± 0.01167 |

For the eight-sheet SIMD request, the eighth-minus-first paired difference is
-4.38361 ± 0.00948 for rainbow and 0.49157 ± 0.00286 for Phoenix. The paired
standard error uses the shared paths *within* each batch; it is not the standard
error of a difference between libraries. The first and eighth SIMD rainbow
estimates are 0.94 and 0.93 of their own standard errors from Stulz. The
Phoenix estimates differ from the independent reference by 0.47 and 0.26
combined standard errors, treating the streams as independent. These single-seed
checks are consistent with sampling uncertainty but do not establish accuracy
across seeds, contracts, or extreme inputs; float rounding and barrier decisions
are additional limitations of the SIMD implementation.

Reproduce from the repository root (install QuantLib 1.44 in the Python
environment; choose an available CPU):

```sh
g++ -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/current_comparison.cpp -o /tmp/current_comparison
taskset -c 0 /tmp/current_comparison 100000 30
taskset -c 0 python benchmarks/quantlib_rainbow.py 100000 30
taskset -c 0 python benchmarks/quantlib_phoenix.py 100000 42
```

The earlier [scalar comparison](structured-benchmarks.md) and
[SIMD benchmark](vectorised-structured.md) are historical measurements and
should not be combined with these timings to infer a speedup.
