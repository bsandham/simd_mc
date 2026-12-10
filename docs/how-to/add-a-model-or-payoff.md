# Add a model, barrier or payoff

The pricing engine is a template parameterised on six policy types. Each policy
is an ordinary struct with one method; there is no inheritance, no virtual call
and no runtime dispatch on the hot path. Adding one is a header plus a line in
your call site.

```cpp
template <typename M, typename V>
concept DiffusionModel = requires(M model, V spot, V normals, typename V::value_type dt) {
    { model.evolve(spot, normals, dt) } -> std::same_as<V>;
};
```

The six extension points, where they live, and whether they sit in the hot loop:

| Concept | Header | Method | Hot path |
|:--|:--|:--|:--:|
| `DiffusionModel` | `models/` | `evolve(spot, Z, dt) -> V` | yes |
| `BarrierCondition` | `barriers/` | `check(before, after, uniforms, dt, alive) -> MaskV` | yes |
| `Payoff` | `payoffs/` | `evaluate(terminal, survival_weight) -> V` | yes |
| `RandomEngine` | `rng/` | `next_normal() -> V`, `next_uniform() -> V` | yes |
| `RefillPolicy` | `refill/` | `fill(lanes, vacated) -> void` | no |
| `CompactionStrategy` | `compaction/` | `maybe_compact(lanes) -> bool` | no |

`V` is `simd_mc::FloatV` (`stdx::native_simd<float>`), so a policy sees a whole
register of paths, never a scalar.

## A new diffusion model

```cpp
// models/cev.hpp
#pragma once
#include "../core/simd_compat.hpp"
#include <cmath>

namespace simd_mc::models {

/// dS = r S dt + sigma S^beta dW, in log space per step.
struct CEV {
    float risk_free_rate = 0.05f;
    float volatility     = 0.20f;
    float beta           = 0.75f;

    float drift_per_step = 0.0f;
    float vol_sqrt_dt    = 0.0f;

    void set_timestep(float dt) {
        drift_per_step = (risk_free_rate - 0.5f * volatility * volatility) * dt;
        vol_sqrt_dt    = volatility * std::sqrt(dt);
    }

    template <typename V>
    [[nodiscard]] V evolve(V spot, V Z, float /*dt*/) const {
        V exponent = V(drift_per_step) + V(vol_sqrt_dt) * Z;
        return spot * simd_exp(exponent);
    }
};

} // namespace simd_mc::models
```

Two rules matter more than the maths:

1. **Use the `simd_*` math helpers.** `std::exp` on a `simd` type is not
   vectorised by libstdc++; `simd_mc::simd_exp` is the minimax polynomial that
   compiles to a `vfmadd` chain. See [Assembly verification](../explanation/assembly-verification.md).
2. **Precompute per-step constants in `set_timestep`.** The engine calls it once
   per simulation; anything derived from `dt` belongs there, not in `evolve`.

A model with state that changes per step (local vol, calibrated surfaces) can
keep its own per-step cache — `evolve` is `const`, so make the cache mutable or
precompute into members the way `GBM` does.

## A new payoff

```cpp
// payoffs/digital.hpp
#pragma once
#include "../core/simd_compat.hpp"

namespace simd_mc::payoffs {

struct DigitalCall {
    float strike = 100.0f;

    template <typename V>
    [[nodiscard]] V evaluate(V terminal, V survival_weight) const {
        V value = V(0.0f);
        stdx::where(terminal > V(strike), value) = V(1.0f);
        return value * survival_weight;
    }
};

} // namespace simd_mc::payoffs
```

`survival_weight` carries the bridge-corrected survival probability, so a payoff
that ignores it is implicitly a hard-check payoff. Multiply by it unless you know
why not.

## A new barrier

`check` receives the pre- and post-step spots, the per-step uniforms and the
prior aliveness mask, and returns the new mask. The existing implementations in
`barriers/single_barrier.hpp` show both the hard check and the Brownian-bridge
correction; the bridge version is the one to copy if your barrier needs
between-step crossing probability.

## Wiring it up

Nothing registers, nothing is looked up:

```cpp
auto result = simd_mc::price(models::CEV{.volatility = 0.25f},
                             barriers::DownAndOut{.level = 80.0f},
                             payoffs::DigitalCall{.strike = 100.0f},
                             config);
```

If the concepts are satisfied, it compiles. If not, the compiler error names the
concept and the missing expression.

## Test it

Add a case to the nearest existing suite in `src/tests/` — the convergence tests
compare against closed-form prices, which is the cheapest way to catch a policy
that is fast and wrong. If your contract has no closed-form price, assert an
invariant instead (knock-out plus knock-in equals the vanilla price, monotonicity
in the barrier level, or that `paths_simulated` is exact), as
`test_engine_invariants.cpp` does.

## Skip finished structured-product quotes

For a path-dependent product, a quote is finished only when no later event
can change its value. Track that state per quote and lane, and preserve any
cashflows already paid. `BlockTermination` checks only valid lanes, which is
important for the last, partially filled SIMD block:

```cpp
#include <simd_mc/core/block_termination.hpp>

// valid is the block's existing mask of real paths (false for padded lanes).
simd_mc::BlockQuoteTermination<MaskV> termination(quotes.size());
termination.reset(valid);
std::vector<MaskV> done(quotes.size(), MaskV(false));

for (auto observation : schedule) {
    evolve_to(observation); // use the product's own path and RNG state
    for (std::size_t q = 0; q < quotes.size(); ++q) {
        if (termination.finished(q)) continue;
        // Record the present value of this event's cashflows before marking
        // called or matured lanes, including known deferred payments.
        apply_cashflows_and_update_done(q, observation, valid, done[q]);
        termination.retire(q, done[q]);
    }
    if (termination.all_finished()) break;
}
// Accumulate every quote's retained present value for valid lanes, including those
// that finished early; do not add padded lanes to statistics.
accumulate_cashflows(valid);
```

The functions and state in this sketch belong to the new product. A quote's
`done` mask must be monotonic and include maturity where appropriate. Reset the
tracker for each block; resetting it with an empty valid mask marks every quote
finished. A block may stop evolving only after every
quote is finished; if another quote remains live it still needs the same path.

Establish the random stream at the block boundary before allowing early exits.
The fixed-width structured engine derives a separate Philox stream from the
seed and block index, so skipping future draws in one block cannot change later
blocks. A loop sharing a sequential stream across blocks needs an equivalent
independent stream or a fixed draw budget to preserve seeded results. Keep
reductions in a deterministic order if results must match across worker counts.

While any quote remains live, the fixed-width Phoenix engine continues to
validate path evolution for every valid lane in the block, including lanes
whose own quotes have completed. It skips later evolution and its validation
only once the entire block has completed. Product authors should preserve the
range-validation contract of their own engine when applying this pattern.
