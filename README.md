# simd_mc

[![CI](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/simd_mc/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/simd_mc/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![GCC 11+](https://img.shields.io/badge/GCC-11%2B-blue.svg)](https://gcc.gnu.org/projects/cxx-status.html)

**Monte Carlo pricing for barrier options and structured products in C++23.**
The barrier API uses stream-compacting `std::experimental::simd`. Structured
pricing automatically uses SIMD for eligible two-asset sheets, with a general
scalar shared-path engine for other supported cases.
This header-only library uses the [Sobol CMake package](https://github.com/bsandham/sobol#install-and-consume).
OpenMP is optional.

A knock-out barrier option dies the moment its path touches the barrier — but in a
SIMD Monte Carlo that dead path keeps occupying its lane. At a barrier 5% below spot
over 252 daily steps, lane utilisation decays to 25–45% mid-simulation. This library
compacts survivors to the left of the register each step and refills the vacated
lanes with fresh paths, holding utilisation above 90%.

```
before:  [LIVE] [DEAD] [LIVE] [DEAD] [LIVE] [DEAD] [DEAD] [LIVE]
after:   [LIVE] [LIVE] [LIVE] [LIVE] [NEW]  [NEW]  [NEW]  [NEW]
```

## Interactive benchmarks

Open a Quick Bench chart in Compiler Explorer and edit the `Arg` values to rerun it.
Try adding `->Arg(95)` to both curves in the first example.

| Benchmark | What changes |
|---|---|
| [Fixed lanes vs compaction](https://godbolt.org/z/K1zq87cTE) | Move the highest barrier from 50 to 98 with spot at 100. When does refilling lanes pay off? |
| [Separate vs shared paths](https://godbolt.org/z/cqj4WK8jY) | Price 1, 4 or 8 quotes with the same engine, separately or in one batch. |
| [Phoenix early redemption](https://godbolt.org/z/P6oq31WTW) | Vary the autocall level as a percentage of initial spot. Zero disables early redemption. |

Compare CPU times within one run. Each pair uses the same path count. Compaction can
change which draws reach each path, so these timings measure throughput at a fixed
workload. The links pin the headers. CI runs the [examples](benchmarks/quickbench)
against the current checkout.

## Quick start

Install [Sobol v0.5.0 or later](https://github.com/bsandham/sobol/releases/tag/v0.5.0).
If you use a custom installation prefix, point CMake
at it before configuring this project:

```bash
export CMAKE_PREFIX_PATH=/path/to/sobol-prefix
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # tests, seconds
./build/main                                   # demo: 7 pricing scenarios
```

```cpp
#include <simd_mc/simd_mc.hpp>

auto result = simd_mc::price(
    simd_mc::models::GBM{.risk_free_rate = 0.05f, .volatility = 0.20f},
    simd_mc::barriers::DownAndOutBridge{.level = 80.0f, .vol = 0.20f},
    simd_mc::payoffs::Call{.strike = 100.0f},
    simd_mc::SimConfig{.initial_spot = 100.0f, .n_paths = 1'000'000,
                       .n_steps = 252, .T = 1.0f, .risk_free_rate = 0.05f});
// result.price, .std_error, .paths_simulated, .lane_utilisation, .truncated
```

Requirements: GCC 11+ (libstdc++ is the only implementation of
`std::experimental::simd`), `-std=c++23`, x86-64. Bazel users, see [build without CMake](https://bsandham.github.io/simd_mc/how-to/build-with-bazel/).

The default SIMD sampler stratifies paths within each issued vector and reports
pathwise standard errors. Use `price_batch_paired` for fixed barriers or
`structured::simd::price_rainbow_net` and `price_phoenix_net` for whole-net sampling.
See [sampling and numerics](docs/explanation/architecture.md#sampling) for replicated
error estimates and path construction options.

To install the headers and consume them from another CMake project:

```bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --install build
```

```cmake
find_package(simd_mc CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE simd_mc::simd_mc)
```

Set `CMAKE_PREFIX_PATH` to the install prefix when configuring the consumer.
Include the Sobol prefix too if installed separately. The exported target finds
Sobol transitively, requires C++23
and propagates OpenMP when it was found and
enabled during installation (`SIMD_MC_ENABLE_OPENMP=OFF` disables it).

A double knock-out uses `barriers::DoubleKnockOut{80.0f, 120.0f}`
with `price`; touches on the initial spot or any discrete grid date terminate it.
`price_knock_in` prices the corresponding European knock-in by analytic GBM
vanilla minus simulated zero-rebate knock-out. See the
[supported products catalogue](docs/reference/products.md) for scope and limits.

## Structured products

The structured pricing API models correlated GBM assets and prices worst-of
Phoenix notes and best/worst rainbow options on shared paths. It reports quote
standard errors and paired differences to the first quote; observation and
payment times are distinct. See the [contract details and usage example](docs/structured_products.md).

For eight compatible sheets, shared paths reduced median single-worker CPU latency
from 86.48 to 31.28 ms for rainbow options and from 229.82 to 78.30 ms for
Phoenix notes in one local measurement. Paired standard errors quantify sampling
uncertainty in quote differences. See [structured benchmarks](docs/explanation/structured-benchmarks.md)
for the workload and caveats.

`structured::price` uses SIMD for eligible two-asset Phoenix and rainbow sheets
with a shared schedule. `structured::simd` provides the explicit SIMD entry
points. The opt-in `structured::simd::price_phoenix_compact` packs surviving
paths between observations, removing a path once all its quotes have terminated;
it uses a different random stream. `structured::scalar` provides the double-precision reference and
supports other asset counts and heterogeneous schedules. Numerical checks
include a two-asset best-of call against the Stulz formula and Phoenix cases
against deterministic and scalar references; they do not validate every contract
or model. See [vectorised structured pricing](docs/explanation/vectorised-structured.md)
and the [current comparison](docs/explanation/current-comparison.md) for scope,
measurements and caveats.

The engine also supports [dated Phoenix lifecycle valuation](docs/phoenix-lifecycle.md)
and [paired finite-bump spot delta](docs/structured_products.md). It is a
research and prototyping tool; calendars, operational settlement, broader risk,
market data integration and validation remain among the [production gaps](docs/production-roadmap.md).

For compatible discrete barrier quotes, `price_batch` shares paths across the
sheet. `price_batch_compact` also reuses lanes after every quote on a path has
knocked out; it can help early-termination workloads, while bookkeeping can
outweigh the savings. Both support covariance-aware portfolio weights. See the
[batch API](docs/reference/api.md#price_batch_compact) for work metrics and
random-stream details.

## Why believe the numbers

- **[Assembly-verified kernels.](https://bsandham.github.io/simd_mc/explanation/assembly-verification/)**
  Vectorised `exp`, `log`, `sincos`, Sobol draws, the SIMD step counter and the compaction
  paths are checked against generated assembly — no `call expf` survives. Every claim
  comes with the `grep` that checks it.
- **Validated against closed form.** Vanilla against Black-Scholes, barriers against the
  continuous-monitoring analytical price, knock-in via knock-in/knock-out parity, and the
  Brownian-bridge correction cutting discrete-monitoring error 9.1x.
- **Barrier batch measurement.** Eight compatible barrier quotes in one shared-path batch: 76.4 ms
  versus 694.5 ms as eight separate prices (9.1x). Details and caveats in
  [benchmark results](https://bsandham.github.io/simd_mc/explanation/benchmarks/).
- **Tests gate it.** CTest targets on GCC 14 in CI, including a compile-only check
  of the AVX-512 path on hosts that cannot run it.

| Feature | Verified in assembly |
|:--|:--:|
| `exp()` / `log()` / `sincos()` minimax polynomials | yes |
| Digitally shifted Sobol draws | packed XOR and mantissa conversion |
| AVX-512 `VCOMPRESSPS`, AVX2 lane permutations and SSE2 numeric shuffles | yes |
| SIMD step counter (`IntV`) | `vpcmpd` + masked `vpsubd` |
| Brownian bridge as a compile-time toggle | `if constexpr`, compiles to nothing |
| Welford variance + Chan's parallel merge | yes |
| OpenMP scaling, 1 → 4 fixed cores | 3.97x |

## Read the assembly first

[One monitoring step, 12 instructions](https://godbolt.org/z/xh97q4167) — the engine's
hot loop written as plain C++ over one register's worth of lanes, with GCC's vectoriser
saying so in the pane: `optimized: loop vectorized using 64 byte vectors`.

| Source | Instructions |
|:--|:--|
| `spot[i] += shock` | `vaddps` |
| `spot[i] > barrier` | `vcmpps` → `k1` |
| `steps_left[i] = alive ? n-1 : 0` | `vpaddd {...}{k1}{z}` |

12 instructions, no call, no scalar lane loop, no constant pool. Source:
[`examples/barrier_step.cpp`](examples/barrier_step.cpp). The library's `exp`/`log`/`sincos`
kernels are explicit SIMD and too long to read as a listing — they are checked by
`grep` and in CI instead, see
[assembly verification](https://bsandham.github.io/simd_mc/explanation/assembly-verification/).

## Documentation

| | |
|:--|:--|
| [Getting started](https://bsandham.github.io/simd_mc/tutorials/getting-started/) | build, test, price a contract |
| [The dead lane problem](https://bsandham.github.io/simd_mc/explanation/dead-lanes/) | why compaction is worth the shuffle |
| [Architecture](https://bsandham.github.io/simd_mc/explanation/architecture/) | the six policy concepts, the data flow |
| [API overview](https://bsandham.github.io/simd_mc/reference/api/) | entry points, config, result fields |
| [Generated C++ reference](https://bsandham.github.io/simd_mc/api/) | every symbol, from clang (MrDocs) |
| [Run the benchmarks](https://bsandham.github.io/simd_mc/how-to/run-the-benchmarks/) | reproduce every table |
| [Benchmark results](docs/explanation/benchmarks.md) | barrier and batch measurements |
| [Current structured comparison](docs/explanation/current-comparison.md) | current CPU pricing comparisons and caveats |
| [Vectorised structured pricing](docs/explanation/vectorised-structured.md) | SIMD scope, validation and implementation |
| [Structured benchmarks](docs/explanation/structured-benchmarks.md) | structured-product measurements and caveats |
| [FinancePy comparison](docs/explanation/financepy-benchmark.md) | independent rainbow comparison and timing |
| [Structured product pricing](docs/structured_products.md) | contracts, conventions and examples |
| [Phoenix lifecycle valuation](docs/phoenix-lifecycle.md) | dated fixings and seasoned valuation |
| [Production roadmap](docs/production-roadmap.md) | deployment gaps and acceptance criteria |
| [Add a model or payoff](https://bsandham.github.io/simd_mc/how-to/add-a-model-or-payoff/) | one struct, one method |
| [Literature](https://bsandham.github.io/simd_mc/explanation/literature/) | the papers behind the numerics |

## Contributing

Bug reports, new policies and benchmark results on other hardware are all welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md). Release history: [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
