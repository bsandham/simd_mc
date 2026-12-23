# API overview

One header, `#include <simd_mc/simd_mc.hpp>`, pulls in everything below. The
full generated reference — every concept, policy and member with its clang-derived
signature — is at [Generated C++ reference](../api/index.html) (built with
[MrDocs](https://github.com/cppalliance/mrdocs) from these headers on every docs
build).

## Entry points

### `price`

```cpp
template <typename Model, typename Barrier, typename PayoffFn>
SimulationResult price(Model model, Barrier barrier, PayoffFn payoff, SimConfig config);
```

The general path. Split the path count across threads, SIMD lanes inside each
thread, merge the per-chunk statistics with Chan's parallel Welford algorithm.
Works for any combination of models, barriers and payoffs that satisfy the
concepts.

### `price_knock_in`

```cpp
auto result = simd_mc::price_knock_in(
    simd_mc::models::GBM{.risk_free_rate = 0.05f, .volatility = 0.20f},
    simd_mc::barriers::DoubleKnockOut{80.0f, 120.0f},
    simd_mc::payoffs::Call{.strike = 100.0f},
    simd_mc::SimConfig{.initial_spot = 100.0f, .n_paths = 100'000,
                       .n_steps = 252, .T = 1.0f, .risk_free_rate = 0.05f});
```

Uses the exact analytic GBM vanilla price minus the simulated matching zero-rebate
knock-out. The result's standard error is the knock-out Monte Carlo standard
error. Supports European calls and puts with single up/down barriers (including
bridge barriers with matching model volatility) and discrete double barriers.
Rare knock-ins can suffer cancellation and sampling noise; compare the result
with its standard error and increase paths as appropriate.

### `price_batch`

```cpp
inline BatchResult price_batch(models::GBM model, std::span<const BatchQuote> quotes,
                               SimConfig config, std::span<const double> weights = {});
```

Prices several discrete barrier quotes on shared GBM paths. The path evolution,
terminal payoff, weighted portfolio payoff, and per-lane statistics use SIMD.
Quotes share GBM parameters, initial spot, maturity, and monitoring grid.
Pass `weights` to get a pathwise portfolio estimate whose standard error
accounts for covariance between quotes.

```cpp
std::array quotes{
    simd_mc::BatchQuote{.barrier = 80.0f, .strike = 90.0f},
    simd_mc::BatchQuote{.barrier = 85.0f, .strike = 100.0f}
};
auto batch = simd_mc::price_batch(
    simd_mc::models::GBM{.volatility = 0.20f}, quotes,
    simd_mc::SimConfig{.n_paths = 100'000, .n_steps = 252});
// batch.quotes[i] -> price, std_error, paths_simulated, lane_utilisation
```

### `price_batch_compact`

```cpp
inline BatchResult price_batch_compact(models::GBM model, std::span<const BatchQuote> quotes,
                                       SimConfig config, std::span<const double> weights = {});
```

This opt-in alternative accepts the same discrete, zero-rebate up/down knock-out
calls and puts and shared grid as `price_batch`. Monitoring includes the initial
spot and every simulation step, including maturity; touching a barrier knocks
out the quote. A path remains live until every quote on it has knocked out or it
reaches maturity. Completed lanes are reused for new paths. `compaction_threshold` controls when
vacant lanes are packed: positive values are clamped to the SIMD width; zero
selects the default (one for at least 128 steps, two for shorter grids), and
a negative value throws `std::invalid_argument`. Vacancies below the threshold are refilled in place, and packing
stops after all paths have been admitted. Optional weights must
match the quote count; the pathwise portfolio estimate includes quote covariance.

`price_batch` uses fixed blocks, while the compact route can reduce issued work
when many paths terminate early. Compaction and per-completion bookkeeping also
cost time, so benchmark the actual quote sheet. Compaction changes which random
numbers are assigned to paths: even with the same internal seed, the two routes
need not produce identical estimates. Compare differences against their standard
errors. Both routes — and `price()` — take their base stream from
`SimConfig.seed` (default 42); chunk `c` of a run uses
`seed + c * 1000003`, so the same seed and thread/chunk layout reproduce a
run, while changing the seed draws a different stream.

Every quote and the optional portfolio share the batch's work counters:
`live_lane_steps` counts live paths evolved across steps, `issued_lane_steps`
counts SIMD lane slots issued for evolution (including inactive slots), and
`lane_utilisation` is their ratio, or zero when no work was issued. These are
batch-level measures, not individual quote survival rates.

### `price_batch_paired`

```cpp
inline BatchResult price_batch_paired(models::GBM model, std::span<const BatchQuote> quotes,
                                      SimConfig config, std::span<const double> weights = {});
```

The fixed-block batch route with two successive shocks drawn from each
Box–Muller pair. It accepts the same quotes, weights and config as
`price_batch`, but multi-step paths use a different seeded stream, so its
estimates need not match `price_batch` at the same `SimConfig.seed` — compare
against the standard errors. With `n_steps == 1` there is no second use for
the paired transform and it delegates to `price_batch` unchanged.

### `price_conditional_last_step`

Opt-in conditional estimator for built-in GBM, discrete single barriers and
European calls/puts. It simulates every monitoring date but the last through the
SIMD engine, then integrates the final GBM transition in double precision. On the
workloads measured in this repository the CDF cost outweighed the variance
reduction, so `price()` stays the default; the function exists because the
crossover flips for very short-dated contracts, and it is a worked example of
trading vector throughput for estimator precision.

### `lattice::price_american`

```cpp
#include <simd_mc/lattice/american.hpp>

simd_mc::lattice::AmericanOption option{
    .type = simd_mc::payoffs::OptionType::Put,
    .spot = 100.0, .strike = 100.0, .rate = 0.05,
    .dividend = 0.02, .volatility = 0.20, .maturity = 1.0,
    .steps = 1000};
double price = simd_mc::lattice::price_american(option);
```

This standalone Cox–Ross–Rubinstein lattice prices a single-asset American
vanilla call or put under risk-neutral GBM with constant rate, continuous
dividend yield and volatility. It checks exercise at every lattice time node,
including the initial date and maturity. The price is deterministic and subject
to lattice discretization. Check convergence as `steps` increases.

Inputs must be finite, spot and strike positive, volatility and maturity
nonnegative, and `steps` positive. Zero maturity returns intrinsic value. With
zero volatility the pricer evaluates exercise on the deterministic path at the
grid dates. For positive volatility, the grid must admit a risk-neutral
probability between zero and one. Increasing `steps` can make a coarse grid
usable. Invalid parameters or probabilities throw `std::invalid_argument`.
Unrepresentable numerical ranges throw `std::overflow_error`. Terminal setup is
scalar, and backward induction uses SIMD across lattice nodes.

See the [native QuantLib comparison](../explanation/american-benchmarks.md)
for pricing times and numerical differences at several step counts.

## Closed forms

`#include <simd_mc/analytic/barrier.hpp>` prices barrier calls without any
simulation at all, for the cases where the Monte Carlo is more than the problem
needs:

```cpp
simd_mc::analytic::BarrierOption o{
    .spot = 100.0, .strike = 100.0, .barrier = 80.0,
    .rate = 0.05, .dividend = 0.0, .volatility = 0.20, .maturity = 1.0};

double continuous = simd_mc::analytic::down_and_out_call(o);         // exact
double monitored  = simd_mc::analytic::down_and_out_call_bgk(o, 252); // approximation
```

| Function | What it prices |
|:--|:--|
| `down_and_out_call(o)` | down-and-out call, continuous monitoring, no rebate — exact, a handful of normal CDFs |
| `down_and_out_call_bgk(o, steps)` | the same formula at the barrier shifted by `bgk_shifted_barrier()`, approximating monitoring on `steps` equally spaced dates |
| `up_and_out_call(o)` | up-and-out call, continuous monitoring, no rebate — exact; zero when the strike is at or above the barrier |
| `bgk_shifted_barrier(barrier, vol, T, steps, up)` | the shifted level itself: `H*exp(-/+ beta*sigma*sqrt(T/steps))`, `beta = 0.5825971` |

The shift is the Broadie–Glasserman–Kou continuity correction, which is the
cheapest way to account for discretely monitored barriers. It is an
**approximation**: its error grows as the barrier approaches spot and as
monitoring gets sparser, and on a coarse grid near the barrier it can exceed the
standard error of `price()`. Price the same contract with
`barriers::DownAndOut` and compare before quoting it.

```cpp
auto mc = simd_mc::price(gbm, simd_mc::barriers::DownAndOut{.level = 80.0f},
                         simd_mc::payoffs::Call{.strike = 100.0f}, config);
// if analytic::down_and_out_call_bgk(o, config.n_steps) agrees with mc.price to
// the accuracy you need, the simulation was unnecessary
```

The analytic barrier header covers the down-and-out and up-and-out calls
(there is no BGK variant of the up-and-out form). The separate
`price_knock_in` entry point uses a simulated knock-out and analytic GBM vanilla.

## Configuration

```cpp
struct SimConfig {
    float initial_spot        = 100.0f;
    int   n_paths             = 100'000;
    int   n_steps             = 252;
    float T                   = 1.0f;
    float risk_free_rate      = 0.05f;
    int   n_threads           = 0;     // 0 = hardware concurrency
    int   compaction_threshold = 0;    // 0 = calibrated default
    std::uint32_t seed         = 42;   // base RNG stream
};
```

| Field | Notes |
|:--|:--|
| `n_paths` | exact path count, not a multiple of the SIMD width; lanes are refilled until it is met |
| `n_steps` | monitoring dates per path; 252 is daily for one year |
| `n_threads` | `0` auto-detects, `1` forces serial — use it when comparing numbers |
| `compaction_threshold` | vacant-lane count at which compaction runs; `0` uses the calibrated sweep value, negative throws |
| `seed` | base RNG stream for `price()` and the batch routes; chunk `c` uses `seed + c * 1000003` |

## Result

```cpp
struct SimulationResult {
    double price = 0.0;
    double std_error = 0.0;
    int    paths_simulated = 0;
    double lane_utilisation = 0.0;
    bool   truncated = false;
    // Welford accumulators, kept public for merging:
    double welford_mean, welford_m2, discount_factor;
    std::int64_t live_lane_steps, issued_lane_steps;
};
```

`truncated` is the one field to check before trusting a number: it is set when
the requested path count could not be reached exactly (a refill ran out of
budget). `lane_utilisation` is `live_lane_steps / issued_lane_steps` and is the
honest measure of how much of each register did work.

`welford_merge(a, b)` combines two results — it throws if their discount factors
disagree, because averaging across maturities is meaningless.

## Policies

```cpp
namespace simd_mc::models     { struct GBM; }
namespace simd_mc::barriers    { enum class Direction; struct SingleBarrier; struct None; }
namespace simd_mc::payoffs     { enum class OptionType; struct European; }
namespace simd_mc::refill      { struct Independent; struct AntitheticPreferred; }
namespace simd_mc::compaction  { struct EveryStep; struct Adaptive; }
namespace simd_mc::rng         { template <typename V> class Sobol; }
```

| Alias | Equivalent |
|:--|:--|
| `barriers::DownAndOut` | `SingleBarrier<Direction::Down, false>` |
| `barriers::UpAndOut` | `SingleBarrier<Direction::Up, false>` |
| `barriers::DownAndOutBridge` | `SingleBarrier<Direction::Down, true>` |
| `barriers::UpAndOutBridge` | `SingleBarrier<Direction::Up, true>` |
| `payoffs::Call` / `payoffs::Put` | `European<OptionType::Call/Put>` |

`SingleBarrier` carries `level` and (for bridge variants) `vol`; `GBM` carries
`risk_free_rate`, `dividend_yield` and `volatility`. `DoubleKnockOut` has
`lower` and `upper` levels; touching either on the initial date or any discrete
grid date, including maturity, knocks out with no rebate. `price_knock_in`
provides parity pricing for the corresponding knock-in.

## SIMD types

| Name | Type | Register |
|:--|:--|:--|
| `FloatV` | `stdx::native_simd<float>` | ZMM/YMM |
| `IntV` | `stdx::rebind_simd_t<int32_t, FloatV>` | ZMM/YMM |
| `MaskV` | `stdx::native_simd_mask<float>` | k-register on AVX-512 |

`simd_mc::simd_width` is `FloatV::size()` — 8 on AVX2, 16 on AVX-512. Report it
when you report a timing; it is the single biggest confounder.

## Constraints worth knowing

- GCC only. `std::experimental::simd` is not implemented in libc++ or MSVC's STL.
- The in-tree CMake build uses `-march=native`. An installed CMake target uses the
  consumer's architecture flags. Numeric lane compaction uses SSE2 shuffles,
  AVX2 permutations or AVX-512 compress instructions on the corresponding builds.
- The batch API supports discrete monitoring only.
- Invalid configs throw `std::invalid_argument` before any simulation:
  `price()` and the batch routes validate `SimConfig` (positive `n_paths`
  and `n_steps`, finite positive `T` and `initial_spot`, finite
  `risk_free_rate`, non-negative `n_threads` and `compaction_threshold`).
