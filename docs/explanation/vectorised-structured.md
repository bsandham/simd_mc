# Vectorised structured pricing

`engine.hpp` evolves one shared path at a time with double precision; it is the
reference implementation. `engine_simd.hpp` is the fast path: `simd::price_phoenix`
and `simd::price_rainbow` evolve `std::experimental::native_simd<float>` lanes —
one SIMD lane per path — reusing the same hand-rolled `simd_exp` and digitally shifted Sobol draws as the
barrier engine.

Include either `<simd_mc/simd_mc.hpp>` or `<simd_mc/structured/engine_simd.hpp>`.

```cpp
using namespace simd_mc::structured;
Market m{{100, 100}, {0.2, 0.2}, {0, 0}, {{1, 0.5}, {0.5, 1}}, 0.05};
std::vector<RainbowTerms> sheets = {{.reference_spots = {100, 100}, .maturity = 1,
    .payment_time = 1, .strike = 1, .notional = 100, .best_of = true, .is_call = true}};
auto quotes = simd::price_rainbow(m, sheets, 100000, 42);
// quotes[0].mean, .std_error, .difference, .difference_std_error
```

## What is vectorised

The path evolution, validation, payoff and per-lane statistics use SIMD:

| Work | Expression |
|:--|:--|
| Box-Muller normals | `Sobol<FloatV>::next_normal_pair()` |
| Correlated GBM step | `spot *= simd_exp(drift + diff * (L @ normal))` — `vfmadd`, polynomial `exp` |
| Worst/best performance | `stdx::min` / `stdx::max` — `vminps` / `vmaxps` |
| Coupon / autocall / downside | masked `select` — `vcmpps` into `k`-registers + `vblend` |
| Quote differences | per-lane, paired against quote 0 |

The Phoenix state machine (memory coupons, autocall, downside barrier) is
expressed as masks, not branches: `active = !done` gates every cashflow, so a
terminated lane contributes nothing, exactly as the scalar engine stops calling
`observe()`.

Per-lane Welford moments use double-precision vectors. At the end of each
256-path group, lane moments are reduced into a centered double-precision group moment; group
moments merge in index order using long-double Chan accumulators. Drift and
discount factors are computed once during setup.

## Scope

This path is deliberately narrow so that every supported case is fully
vectorised and assembly-verified:

- two assets only;
- all products in one call share one observation/payment schedule (rainbow
  additionally shares maturity and payment time);
- `float` path evolution, double SIMD Welford and lane reduction, long-double group merge;
- digitally shifted Sobol draws, deterministic for a fixed seed. The scalar
  engine uses SplitMix64, so comparisons between the engines are statistical.

## Assembly evidence

```
g++ -std=c++23 -O3 -march=native -ffast-math -S -Isrc -Ibuild/_deps/simd_mc_sobol-src/src examples/structured_simd.cpp -o /tmp/structured_simd.s
grep -c "call.*expf" /tmp/structured_simd.s    # 0
grep -c "call.*logf" /tmp/structured_simd.s    # 0
grep -c "call.*sinf" /tmp/structured_simd.s    # 0
grep -c "call.*cosf" /tmp/structured_simd.s    # 0
grep -c "vfmadd"     /tmp/structured_simd.s    # > 0
grep -c "vminps"     /tmp/structured_simd.s    # > 0
grep -c "vmaxps"     /tmp/structured_simd.s    # > 0
grep -c "vpxor"      /tmp/structured_simd.s    # > 0
```

CI runs these checks on every push. The checks cover selected instructions
and calls in the generated translation unit. `structured_avx512_compile` in
CTest also compiles this engine for AVX-512.

## Numerical checks

`test_structured_simd` (CTest `structured_simd`) pins the engine to the same
references as the scalar path:

- two-asset best-of call at strike 100 matches the Stulz closed form
  `15.518527745` within six standard errors (100,000 paths, seed 42);
- zero-volatility Phoenix reproduces the hand-computed `(100 + 2) e^{-0.05·0.25}`
  autocall cashflow exactly (within float rounding);
- eight Phoenix sheets agree with the scalar double engine within five combined
  standard errors;
- repeated calls are bitwise deterministic.

## Performance

The ratios below describe the measured host and workload; performance varies by
machine and configuration. See [how to benchmark](benchmarking.md) for the
methodology and the [current comparison](current-comparison.md) for newer results.

Single worker, both engines, 200,000 paths, 25 timed repetitions, median, on an
AVX2 host (13th Gen Intel Core i5-13420H, GCC 13.3.0, `-O3 -march=native
-ffast-math`). Three separate runs to show the spread:

| Case | run 1 | run 2 | run 3 |
|:--|--:|--:|--:|
| Rainbow, 8 shared sheets | 2.38x | 2.65x | 2.48x |
| Phoenix, 8 shared sheets | 3.85x | 4.15x | 4.23x |

On these runs, the median ratios were roughly **2.4x for rainbow and 4x for
Phoenix**. Phoenix gains more because it has
four observation steps, so the vectorised evolution and `sincos` dominate the
scalar comparison more than rainbow's single maturity step. Adding OpenMP across
groups of paths can improve throughput; the benchmark prints that row
separately because it mixes in the core count and is therefore only comparable
at equal worker counts.

For scale, the absolute single-worker costs measured here were about 270–290
ns/path (rainbow) and 700–760 ns/path (Phoenix) scalar, against 110–114 and
166–183 ns/path vectorised.

## Numeric scope

Each product must have exactly two reference spots. SIMD setup rejects values
outside the normal single-precision range, and detects unsupported exponential,
evolution, ratio, and non-finite payoff results rather than silently returning a
clamped or non-finite quote. `structured::price` can route those inputs to the
double-precision engine. When both Phoenix assets are deterministic, the pricer
reuses the scalar engine for two identical paths and returns zero sampling
error. When one leg is deterministic, setup evaluates its barrier decisions in
double precision and the stochastic leg uses SIMD paths.

The performance figures above predate the range checks and the SIMD moments
implementation and should be remeasured before use for capacity planning. See
[structured profiling](structured-profiling.md) for a newer single-worker
measurement and instruction attribution.

## Threading and determinism

The group loop is OpenMP-parallel (`workers` argument, `0` = all cores). A group
of 256 paths accumulates its blocks sequentially, and groups are merged in index
order, so the reduction tree depends only on the path index — never on the
worker count. Each block also draws from its own Sobol stream keyed on
`(seed, block)`. The result is bit-identical for **any** worker count, the same
guarantee the scalar engine makes; `test_structured_simd` asserts it at 1, 2 and
4 workers.

## Not yet vectorised

- More than two assets, and heterogeneous schedules (the scalar engine's union
  grid) are out of scope by design.
- The cross-group merge uses scalar long-double Chan accumulation; SIMD lane
  moments are reduced within each group first.
