# FinancePy rainbow comparison

This compares FinancePy 1.1.2's `EquityRainbowOption` against the C++ structured engine. Both price a European call on the maximum of two assets with spots 100, volatilities 20%, correlation 0.5, continuous rate 5%, zero dividends, maturity one year, and strikes 100–107. The payoff is `max(max(S1, S2) - K, 0)` discounted to today. Each Monte Carlo quote uses 100,000 terminal paths and seed 42. The random generators differ, so equal seeds do not imply equal paths.

On an Intel Core i5-13420H, GCC 13.3.0, Python 3.12, NumPy 2.3.5 and Numba 0.62.1, with 30 timed repetitions (milliseconds):

| Method | Quotes | p50 | p95 |
| --- | ---: | ---: | ---: |
| FinancePy Monte Carlo, separate | 1 | 15.709 | 18.962 |
| C++ Monte Carlo, shared | 1 | 23.363 | 30.597 |
| FinancePy Monte Carlo, separate | 8 | 120.408 | 137.379 |
| C++ Monte Carlo, shared | 8 | 88.367 | 105.678 |
| C++ Monte Carlo, separate | 8 | 232.221 | 656.016 |
| FinancePy analytical Stulz, raw curve | 1 | 0.238 | 0.339 |
| FinancePy analytical Stulz, raw curve | 8 | 2.203 | 2.640 |

The C++ benchmark runs with one thread. FinancePy's separate calls each regenerate paths; the shared C++ run evaluates all strikes on the same paths. FinancePy uses 50,000 antithetic pairs, while the C++ method uses its own random simulation. Thus 100,000 paths do not imply equal estimator variance. Timings include option construction in FinancePy and pricing setup in C++; they exclude Python imports, compilation, and one warmup per case. FinancePy's first MC warmup took 3,125 ms, including Numba compilation or cache loading; subsequent warmup for eight calls took 129 ms. The analytical warmups were 1.140 and 2.179 ms. The samples were collected in separate runs on a shared machine; the large C++ separate p95 illustrates timing variability. The recorded analytical timings use the raw curve and therefore the different effective rate explained below. The current script also times a matched analytical case; no timing for that case is claimed in this table. The analytical method is not a like-for-like Monte Carlo throughput comparison.

At strike 100 the independent analytical value is 15.51853: the Stulz closed form evaluated at a continuous 5% rate, produced by QuantLib 1.44's `StulzEngine` (see [structured benchmarks](structured-benchmarks.md)) and by the Gaussian quadrature inside the reproduce script below. FinancePy Monte Carlo returned 15.54154 and C++ returned 15.60394 with standard error 0.05327; both lie within Monte Carlo sampling error of that value (0.65 and 1.60 standard errors respectively, and a 4,000,000-path C++ run gives 15.51982 ± 0.00843). FinancePy 1.1.2's `EquityRainbowOption.value()` analytical Stulz returned 15.60618 instead — an outlier caused by a rate-convention bug: `value()` reads `discount_curve.zero_rate()`, which defaults to annual compounding and returns exp(0.05) − 1 = 0.0512711 for this flat 5% continuous curve, and then treats that number as the continuously compounded rate in both the drift and the discount factor. `value_mc()` does not share the bug because it reconstructs the rate via −log(df)/t. The script separately reports `financepy_raw_stulz` and `financepy_matched_stulz`. The matched case uses a `FlatDiscountCurve` subclass whose default `zero_rate()` returns the continuous rate; its discount factors remain those of the original curve. At strike 100 the matched value is 15.518526712. Independent conditional Gaussian quadrature gives 15.518527745 at 5% and 15.606179839 at the raw method's effective 5.1271096% rate, confirming the convention difference. The script checks both against quadrature for all eight strikes, allowing 0.00005 for FinancePy's numerical bivariate normal approximation. It independently regenerates FinancePy's adjacent antithetic pairs and verifies their mean against `value_mc`; at strike 100 their standard error is 0.035394336. The FinancePy raw analytical result is therefore not a valid reference for a continuous 5% model, and the near-coincidence of the C++ estimate with it does not establish correctness; agreement with the QuantLib Stulz value is the meaningful check. These observations support agreement for this case; they are not a proof of equivalence across products or parameter ranges.

Reproduce from the repository root:

```sh
python3 -m venv /tmp/simd_mc_bench_venv
/tmp/simd_mc_bench_venv/bin/pip install FinancePy==1.1.2 scipy==1.16.3
/tmp/simd_mc_bench_venv/bin/python benchmarks/financepy_rainbow.py 100000 30
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/structured_benchmark.cpp -o /tmp/structured_benchmark
/tmp/structured_benchmark 100000 30
```

FinancePy requires an even path count. The nearest-rank p95 and median are calculated after sorting 30 observations. One untimed warmup precedes each measured case. Compilation and CPU characteristics affect results.
