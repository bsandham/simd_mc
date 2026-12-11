# How to benchmark without lying to yourself

Wall-clock milliseconds are the worst thing to publish: they depend on the CPU,
its turbo behaviour, the cache, the background load, and the temperature. A
number measured on one laptop tells a reader on another machine nothing.

`simd_mc` reports numbers that survive that. Two of them are the headline:

1. **The ratio.** Scalar and vectorised engines run in the same process, back to
   back, on the same inputs. Dividing one by the other cancels CPU speed, cache
   size and clock behaviour. "The vectorised engine is 3.8x the scalar one" is a
   claim that plausibly transfers to your machine; "18.5 ms" is not.
2. **Normalised cost.** Nanoseconds per path, and reference cycles (`RDTSC`) per
   path. Cycles per path is frequency-invariant, so it does not move when the
   governor changes its mind.

Every run also prints a **provenance header** — CPU model, ISA, SIMD width,
compiler, flags — so a number is never quoted without the machine that produced
it. And the harness **fails** (exit code 2) if the two engines disagree beyond
five combined standard errors, so a timing run cannot hide a broken kernel.

```
g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src \
    benchmarks/benchmark_structured_simd.cpp -o /tmp/bsimd
/tmp/bsimd                # 100k paths, 25 repeats
/tmp/bsimd 400000 30 4    # 400k paths, 30 repeats, 4 workers
```

Output is CSV with `#` comments, so it pipes into anything:

```
# cpu: 13th Gen Intel(R) Core(TM) i5-13420H
# isa: avx2  simd_width: 8 floats
# compiler: gcc 13.3.0
case,engine,workers,median_ms,min_ms,ns_per_path,cycles_per_path
rainbow8,scalar,1,26.794,22.550,267.941,699.6
rainbow8,simd,1,10.973,7.928,109.733,286.5
...
# machine-independent comparison (same process, same inputs)
case,scalar_ns_per_path,simd_ns_per_path,speedup_scalar_over_simd
# pure vectorisation gain (both single-worker, 1 to 1)
phoenix8,699.662,184.798,3.79x
# total (scalar single-worker baseline vs vectorised at requested workers)
phoenix8,699.662,74.299,9.42x
# agreement: within 5 combined standard errors
```

## Reading the two ratios

- **Pure vectorisation gain** (scalar 1 worker vs SIMD 1 worker) isolates the
  SIMD work. This is the number that should be stable across machines, because
  it is bounded by `simd_width` and the arithmetic intensity of the loop.
- **Total gain** (scalar 1 worker vs SIMD at N workers) is what a user actually
  gets, but it mixes in core count, so it is only comparable at equal N.

## Why not just use `perf`?

Hardware counters are better evidence still, and complementary:

```sh
perf stat -e cycles,instructions,branches,branch-misses, \
             fp_arith_inst_retired.256b_packed_single \
             ./build/benchmark_structured_simd 100000 5 1
```

`fp_arith_inst_retired.*_packed_single` is a direct count of vector FP
operations — it proves the vectorisation is real, independently of any timing.
It is not wired into CI because it needs privileged access on most runners;
run it locally when you want the strongest possible statement.

## What the harness measures

Eight Phoenix sheets and eight rainbow sheets, two correlated GBM assets,
spots and references 100, 20% volatility, 0.5 correlation, 5% rate, 100,000
paths, seed 42. Both engines price all eight on shared paths. The scalar engine
is `structured::scalar::price`, the vectorised engine is `simd::price_phoenix` /
`simd::price_rainbow`.

The engines use different RNG streams (SplitMix64 and digitally shifted Sobol), so equal seeds
do not imply equal paths; the agreement check is statistical, not bitwise.
Repeated identical results within one engine are bitwise reproducible for any
worker count — that is asserted by `test_structured_simd`, not by the benchmark.
