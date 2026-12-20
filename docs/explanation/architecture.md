# Architecture

Six C++20 concepts define every extension point in the engine. Each policy call
is inlined at compile time — there are no virtuals, no `std::function`, and
nothing on the hot path that the compiler cannot see through.

| Concept | Responsibility | Shipped implementation | Hot path |
|:--|:--|:--|:--:|
| `DiffusionModel` | advance spot one step | `models::GBM` | yes |
| `BarrierCondition` | decide which lanes survive | `barriers::SingleBarrier` | yes |
| `Payoff` | terminal value | `payoffs::European` | yes |
| `RandomEngine` | SIMD-width random draws | `rng::Sobol` | yes |
| `RefillPolicy` | what fills recovered lanes | `refill::AntitheticPreferred` | no |
| `CompactionStrategy` | when to compact | `compaction::Adaptive` | no |

Adding a model is one struct with an `evolve()` method — see
[Add a model, barrier or payoff](../how-to/add-a-model-or-payoff.md).

## Layout

```
src/
├── main.cpp                     demonstration across 7 pricing scenarios
└── simd_mc/                     header-only library
    ├── core/                    simd_compat (kernels), lane_register, sim_config
    ├── concepts/                the six concepts above
    ├── models/                  GBM
    ├── barriers/                SingleBarrier (Down/Up × hard/bridge), None
    ├── payoffs/                 European Call/Put
    ├── refill/                  Independent, AntitheticPreferred
    ├── compaction/              EveryStep, Adaptive (+ AVX-512/AVX2/portable paths)
    ├── rng/                     digitally shifted Sobol + Box–Muller
    ├── engine/                  MonteCarloEngine template
    └── api/                     price(), price_batch(), price_conditional_last_step()
```

`src/simd_mc/simd_mc.hpp` includes all of it; there is no compiled translation
unit in the library.

## Data flow of one pricing call

1. `price()` splits `n_paths` into chunks across OpenMP workers (`api/builder.hpp`).
2. Each worker builds a `MonteCarloEngine` with its own Sobol seed and its own
   `LaneRegister` — a register of spots plus the per-lane step counter and
   aliveness mask.
3. Per step, the engine asks the `DiffusionModel` to evolve live lanes, the
   `BarrierCondition` for the new mask, decrements the step counter and asks the
   `CompactionStrategy` whether compacting now pays.
4. Dead lanes are refilled by the `RefillPolicy` from a fresh-path pool.
5. When all lanes have finished, the `Payoff` evaluates survivors and the worker
   returns a `SimulationResult` with Welford accumulators.
6. `welford_merge()` combines the workers' results — Chan's parallel algorithm, so
   the merged variance is as numerically stable as a single-pass accumulation
   over all paths.

## SIMD type mapping

| C++ type | Hardware | Instructions you will see |
|:--|:--|:--|
| `FloatV` = `stdx::native_simd<float>` | ZMM/YMM | `vmulps`, `vaddps`, `vfmadd132ps` |
| `IntV` = `stdx::rebind_simd_t<int32_t, FloatV>` | ZMM/YMM | `vpaddd`, `vpsubd`, `vpmuludq` |
| `MaskV` = `stdx::native_simd_mask<float>` | k-register (AVX-512) / YMM (AVX2) | `kandw`, `korw`, `knotw` |

## Sampling

The default draws use a compile-time table of the first W two-dimensional
Sobol points. Each issued vector gets a fresh digital shift. A single shock
uses one Box–Muller output, so a refilled lane never inherits a cached shock.
The mixed-age compact barrier engine retains this policy.

### Fixed barriers

`simd_mc::price_batch_paired(model, quotes, config, weights)` uses both
outputs for adjacent dates on the same path. Each date updates the extrema
and barrier masks separately. An odd last date discards the spare value.
One-date contracts use the existing single-normal kernel. This is a distinct
seeded stream for multi-step simulations. The reported errors remain pathwise.

### Randomised quasi-Monte Carlo for structured products

A net assigns one point to each global path, with two dimensions per
observation. All 256-path work groups use the same randomisation. Workers
seek to an aligned global index and advance by W paths. A single run of
`price_phoenix_net` or `price_rainbow_net` accepts a power of two from
2 through 2³². Phoenix supports up to 500 observation dates. Both support
`sobol::Scramble::DigitalShift` (default) and `LinearMatrixShift`.

LMS preparation automatically defers the upper 16 directions until a path
requires them. For larger schedules with multiple workers, `replicate`
can prepare up to eight upcoming LMS nets together. It invokes the pricing
callback sequentially in seed order, including for stateful callbacks.
A single worker always prepares the net directly.

For error estimates, aggregate independent randomisations. The example
takes 8 replicates of 8,192 paths each. The returned `std_error` and
`difference_std_error` use the sample standard deviations of quote and
paired spread means divided by the square root of 8. A single net's
pathwise statistics do not capture dependence between points.

```cpp
#include <simd_mc/simd_mc.hpp>

auto price_sheet(const simd_mc::structured::Market& market,
                 const std::vector<simd_mc::structured::PhoenixTerms>& terms) {
    namespace engine = simd_mc::structured::simd;
    return engine::replicate(8, 42, [&](std::uint64_t seed) {
        return engine::price_phoenix_net(market, terms, 8192, seed, 1,
            sobol::Scramble::DigitalShift, engine::PathConstruction::BrownianBridge);
    });
}
```

- `Chronological` generates shocks on demand and can skip unused dates.
- `BrownianBridge` samples the terminal increment first and splits intervals
  breadth first. It handles irregular grids. This is path construction,
  separate from continuous barrier crossing corrections.
  The bridge prepares the full schedule before testing early calls.

Each of these streams changes seeded draws. Compare time at a chosen pricing
error with the same contract and observation schedule. The
[Sobol benchmark report](https://github.com/bsandham/sobol/blob/v0.3.0/benchmarks/investigation/README.md) records the pricing comparisons and the tested workloads.

## Numerics

- **Welford, not sum-of-squares.** Variance accumulates online, so a long run does
  not lose precision to catastrophic cancellation.
- **Chan's merge across threads.** Chunked results combine without a second pass
  over paths and without the instability of naive variance pooling.
- **`float` in the hot loop, `double` in the statistics.** Paths are `float`
  because the bottleneck is memory and register pressure; the accumulating
  statistics are `double` because the sum is where precision actually matters.
- **Exactly `n_paths`.** The engine refills until the requested count is reached
  and reports `truncated` if it could not.

## Design influences

| Source | What it contributes |
|:--|:--|
| **QuantLib** (Ballabio) | separation of instrument, process, engine, payoff |
| **Joshi**, *C++ Design Patterns and Derivatives Pricing* | template-method Monte Carlo loop, strategy for statistics |
| **HFT tradition** (Ghosh, Sapir) | zero-overhead compile-time dispatch, no virtuals on the hot path |
| **Giles** (MLMC, 2008) | hierarchical Monte Carlo with level-dependent strategy |
| **Joe and Kuo** | Sobol direction numbers used by the upstream generator |
| **Lang et al.** (SIGMOD 2018) | AVX-512 stream compaction from database query vectorisation |
| **Roger et al.** (GPGPU 2007) | warp-level stream compaction for rendering |
| **Broadie, Glasserman, Kou** (1997) | continuity correction for discrete barrier options |
| **Andersen, Brotherton-Ratcliffe** (1996) | bridge-corrected barrier monitoring |

Full citations: [Literature](literature.md).
