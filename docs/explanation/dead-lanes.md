# The dead lane problem

## Barrier options in one paragraph

A knock-out barrier option pays `max(S-K, 0)` at expiry *unless* the underlying
touches a barrier level `B` at any monitoring date. If the barrier is hit, the
option is cancelled and pays nothing. Monte Carlo evolves each path
independently:

$$S_{t+\Delta t} = S_t \cdot \exp\left[\left(r - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\; Z\right], \quad Z \sim \mathcal{N}(0,1)$$

With SIMD, `W` paths evolve together across one register. The problem is that
the paths do not die together.

## Why SIMD Monte Carlo stalls

A knocked-out path is dead but still resident. It keeps its lane, receives random
draws, and gets multiplied and exponentiated every step — producing a number
nobody will read. On a `W=8` AVX2 register pricing a barrier 5% below spot over
252 daily steps, lane utilisation falls to **25–45%** by mid-simulation.

This is the CPU analogue of GPU warp divergence, and it is why a "vectorised"
Monte Carlo can spend most of its arithmetic on corpses.

## Stream compaction

When lanes die, compress the survivors to the left of the register and refill the
vacated lanes on the right with fresh paths:

```
Before compaction:  [LIVE] [DEAD] [LIVE] [DEAD] [LIVE] [DEAD] [DEAD] [LIVE]
After compaction:   [LIVE] [LIVE] [LIVE] [LIVE] [NEW]  [NEW]  [NEW]  [NEW]
```

Lane utilisation then stays near 100% for the whole simulation. On the same
workload with a barrier 5% below spot, utilisation measures **92.5%** — the
residual is the tail of each simulation where live paths run out and there is
nothing left to refill with.

The mechanisms behind that number:

| Mechanism | Implementation |
|:--|:--|
| lane selection | AVX-512 `VCOMPRESSPS`, AVX2 permutations, SSE2 numeric shuffles, and a portable fallback |
| refill | fresh paths, with antithetic (sign-flipped) normal draws preferred so recovered lanes are not statistically distinct |
| when to compact | `compaction::Adaptive` measures live-lane density and skips compaction when the shuffle costs more than it recovers (`EveryStep` forces it, for comparison) |
| path accounting | an `IntV` step counter tracks per-lane remaining steps so exactly `n_paths` paths are simulated |

Because the compaction happens in-register, the accounting has to be
in-register too: the step counter is a SIMD integer register, decremented under a
mask, so a compacted lane carries its own remaining horizon with it.

## Discrete monitoring and the Brownian bridge

Checking the barrier only at 252 daily steps misses crossings that happen between
steps, which biases the price upward (fewer knock-outs than reality). The
Brownian bridge correction computes the analytical probability that the
continuous path crossed `B` between two observations:

$$P(\text{cross} \mid S_{t}, S_{t+\Delta t}) = \exp\left(\frac{-2\ln(S_t/B)\ln(S_{t+\Delta t}/B)}{\sigma^2 \Delta t}\right)$$

and kills the lane with that probability using the step's uniform draw. It is a
compile-time choice — `barriers::DownAndOutBridge` versus
`barriers::DownAndOut`; when disabled, the bridge code compiles to nothing at all
(verified with `if constexpr`, not a runtime branch).

Measured effect at `B=85`, 500k paths: error against the continuous-monitoring
analytical price drops from 0.1288 to 0.0141, a 9.1x improvement, for one extra
`exp`/`log` per step per lane. Details in [Benchmark results](benchmarks.md).

## Knock-in by parity

Knock-ins are not a separate policy:

$$V_{\text{knock-in}} = V_{\text{vanilla}}^{\text{BS}} - V_{\text{knock-out}}^{\text{MC}}$$

The Black-Scholes vanilla price is exact, so the knock-in estimate inherits only
the Monte Carlo error of the knock-out leg — and, because both legs are computed
from the same paths, the difference does not re-introduce the bias the
knock-out already has. `test_barrier.cpp` asserts the identity.

## What this is not

- **Not a speedup over a good scalar implementation for every contract.** The win
  is proportional to how much dead-lane waste the contract creates: tight
  barriers, many steps. Far-out barriers with few steps leave little to recover.
- **Not a substitute for Brownian-bridge correction.** Compaction gives you back
  wasted lanes; it does not fix discrete-monitoring bias.
- **Not portable beyond GCC/x86.** It is built on `std::experimental::simd` and
  uses ISA-specific intrinsics where they pay off.
