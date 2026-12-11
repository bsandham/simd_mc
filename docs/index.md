# simd_mc

**Monte Carlo pricing for barrier options and structured products in C++23.**

A knock-out barrier option dies the moment its path touches the barrier. In a
SIMD Monte Carlo that path keeps occupying its lane while doing no work — the
*dead lane* problem. `simd_mc` compacts the survivors to the left of the
register each step and refills the vacated lanes with fresh paths, so lane
utilisation stays above 90% instead of decaying to 25–45%.

The structured engine prices correlated GBM Phoenix notes and rainbow options
on shared paths and reports quote errors and paired uncertainty in differences.
It uses SIMD for eligible two-asset sheets with a shared schedule and the
general scalar engine for other supported cases. Numerical checks cover specific rainbow and
Phoenix cases, not every contract or model. See [vectorised structured
pricing](explanation/vectorised-structured.md) and the [current
comparison](explanation/current-comparison.md) for scope, measurements and caveats.

The header-only build fetches [bsandham/sobol](https://github.com/bsandham/sobol)
from GitHub. OpenMP is optional. [Install the CMake package](tutorials/getting-started.md#install) for use
from another project.

```cpp
#include <simd_mc/simd_mc.hpp>

auto result = simd_mc::price(
    simd_mc::models::GBM{.risk_free_rate = 0.05f, .volatility = 0.20f},
    simd_mc::barriers::DownAndOutBridge{.level = 80.0f, .vol = 0.20f},
    simd_mc::payoffs::Call{.strike = 100.0f},
    simd_mc::SimConfig{.initial_spot = 100.0f, .n_paths = 1'000'000, .n_steps = 252,
                       .T = 1.0f, .risk_free_rate = 0.05f});

// result.price, result.std_error, result.paths_simulated, result.lane_utilisation
```

## Where to go next

| If you want to… | Read |
|:--|:--|
| build it and price something today | [Getting started](tutorials/getting-started.md) |
| understand why compaction is worth it | [The dead lane problem](explanation/dead-lanes.md) |
| reproduce the numbers in this repo | [Run the benchmarks](how-to/run-the-benchmarks.md) |
| add Heston, a new payoff, a new refill rule | [Add a model, barrier or payoff](how-to/add-a-model-or-payoff.md) |
| price structured products or calculate spot delta | [Structured product pricing](structured_products.md) |
| check supported contracts and their limits | [Supported products](reference/products.md) |
| price an American vanilla option | [API overview](reference/api.md#latticeprice_american) |
| value a seasoned Phoenix | [Phoenix lifecycle valuation](phoenix-lifecycle.md) |
| assess deployment gaps | [Production roadmap](production-roadmap.md) |
| compare structured-product measurements | [Structured benchmarks](explanation/structured-benchmarks.md), [FinancePy comparison](explanation/financepy-benchmark.md) |
| compare current structured pricing | [Current comparison](explanation/current-comparison.md) |
| use the vectorised structured path | [Vectorised structured pricing](explanation/vectorised-structured.md) |
| benchmark something and have the numbers mean something | [How to benchmark](explanation/benchmarking.md) |
| look up a type or function | [API overview](reference/api.md) |
| check the SIMD claims yourself | [Assembly verification](explanation/assembly-verification.md) |
| skip CMake entirely | [Build without CMake](how-to/build-with-bazel.md) |

## The short version of the evidence

Everything here is reproducible from this repository; nothing is a vendor claim.

- **Assembly-verified kernels.** Vectorised `exp`, `log`, `sincos`, Sobol draws, the
  step counter and the compaction path are checked against generated assembly,
  with the `grep` commands in the docs. No `call expf` survives.
- **Numerics validated against closed form.** Vanilla prices against
  Black-Scholes, barrier prices against the continuous-monitoring analytical
  formula, knock-in via knock-in/knock-out parity, and Brownian-bridge correction cutting
  the discrete-monitoring error by 9.1x.
- **Barrier shared-path batching.** Eight compatible quotes priced in one SIMD batch
  take 76.4 ms instead of 694.5 ms as eight separate prices (9.1x).
- **Tests in CI.** CTest targets on GCC 14, including a compile-only check
  of the AVX-512 path.
