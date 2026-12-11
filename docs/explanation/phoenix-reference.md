# Independent Phoenix price check

QuantLib 1.44 generates correlated two-asset GBM paths; a separate Python
cashflow function evaluates the Phoenix. This is a Monte Carlo cross-check of
the structured benchmark, not an ORE scripted-trade price or a latency comparison.
It uses spots and reference spots 100, volatility 20%, dividends 0%, correlation
0.5, rate 5%, and quarterly dates through one year. Each date pays a 2% coupon
when the worst performance is at least 70%, with memory for missed coupons.
Autocall returns 100 at the indicated worst-of barrier; absent an autocall,
principal is 100 unless final worst performance is below 60%, when it is 100
times that performance. All cashflows are discounted to their payment date.

The reference uses `StochasticProcessArray` and `GaussianMultiPathGenerator`,
with four steps and eight Gaussian variates per path. It evaluates all eight
quotes on each path. The cashflow function checks deterministic examples covering
an immediate call, coupon memory, downside loss, the downside barrier equality,
and a final call with memory. These examples do not by themselves prove the
simulation or payoff is correct.

Both programs below used 100,000 paths and seed 42. Their random generators
and path construction differ; the results are unpaired even though the numeric
seed matches. Standard errors are per-price Monte Carlo standard errors. The
last column divides the price difference by the square root of the sum of the
two estimated variances. The quotes within each program share paths, so the
rows are correlated and should not be treated as eight independent tests.

| Autocall | C++ price ± SE | QuantLib path price ± SE | Difference / combined SE |
|---:|---:|---:|---:|
| 1.00 | 101.465449 ± 0.011605 | 101.472450 ± 0.011505 | 0.43 |
| 1.01 | 101.543124 ± 0.011687 | 101.550985 ± 0.011548 | 0.48 |
| 1.02 | 101.620463 ± 0.011755 | 101.627486 ± 0.011601 | 0.43 |
| 1.03 | 101.692733 ± 0.011799 | 101.700204 ± 0.011645 | 0.45 |
| 1.04 | 101.763867 ± 0.011821 | 101.771901 ± 0.011650 | 0.48 |
| 1.05 | 101.831096 ± 0.011844 | 101.839642 ± 0.011666 | 0.51 |
| 1.06 | 101.894673 ± 0.011857 | 101.901863 ± 0.011671 | 0.43 |
| 1.07 | 101.953301 ± 0.011853 | 101.960553 ± 0.011668 | 0.44 |

These estimates agree within sampling uncertainty; this does not establish an
exact price or rule out a shared modelling error. A second QuantLib run with
seed 123 yielded prices 101.486601 through 101.971946 (first and last quotes),
with standard errors 0.011290 and 0.011472 respectively.

Reproduce from the repository root (the C++ program prints several rows; use
`phoenix,8,shared`):

```sh
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/structured_benchmark.cpp -o /tmp/structured_benchmark
/tmp/structured_benchmark 100000 1
python -m pip install QuantLib==1.44
python benchmarks/quantlib_phoenix.py 100000 42
python benchmarks/quantlib_phoenix.py 100000 123
```
