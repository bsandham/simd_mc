# simd_mc

[![CI](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/simd_mc/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/simd_mc/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![GCC 11+](https://img.shields.io/badge/GCC-11%2B-blue.svg)](https://gcc.gnu.org/projects/cxx-status.html)

**Monte Carlo pricing for barrier options and structured products in C++23.**
The barrier engine compacts live paths using `std::experimental::simd`.
Structured Monte Carlo runs on SIMD only. **The scalar engine and automatic
retries have been removed.** See [upgrading existing code](docs/reference/api.md#upgrading-existing-code)
for the API and build changes.

A knock-out barrier option dies the moment its path touches the barrier — but in a
SIMD Monte Carlo that dead path keeps occupying its lane. At a barrier 5% below spot
over 252 daily steps, lane utilisation decays to 25–45% mid-simulation. This library
compacts survivors to the left of the register each step and refills the vacated
lanes with fresh paths, holding utilisation above 90%.

```
before:  [LIVE] [DEAD] [LIVE] [DEAD] [LIVE] [DEAD] [DEAD] [LIVE]
after:   [LIVE] [LIVE] [LIVE] [LIVE] [NEW]  [NEW]  [NEW]  [NEW]
```

## What can I price?

| API | Supported | Unsupported |
|---|---|---|
| Single-asset `price` | Vanilla and barrier contracts, including custom policies | Policies missing the [required methods](docs/reference/api.md#upgrading-existing-code) |
| Barrier batches | Discrete up/down knock-outs sharing a spot, maturity and grid | Bridge monitoring or mixed grids in one batch |
| Phoenix | Two assets, matching observation and payment schedules | [Different payment dates across quotes](https://github.com/bsandham/simd_mc/issues/9), even with identical observations |
| Rainbow | Two assets, shared maturity and payment time | [Three-asset baskets](https://github.com/bsandham/simd_mc/issues/10) and other asset counts |
| Compact Phoenix | Both volatilities positive | Zero-volatility legs, [compact delta](https://github.com/bsandham/simd_mc/issues/4) and [compact lifecycle pricing](https://github.com/bsandham/simd_mc/issues/3) |

The [product catalogue](docs/reference/products.md) lists the supported contracts.
Structured pricing rejects incompatible sheets before simulation. If a simulated
value exceeds the supported range, the call reports an error without repricing.

## Interactive benchmarks

Open a Quick Bench chart in Compiler Explorer and edit the `Arg` values to rerun it.
Try adding `->Arg(95)` to both curves in the first example.

| Benchmark | What changes |
|---|---|
| [Fixed lanes vs compaction](https://godbolt.org/z/e8eq14bfY) | Move the highest barrier from 50 to 98 with spot at 100. When does refilling lanes pay off? |
| [Separate vs shared paths](https://godbolt.org/z/v684a7eP3) | Price 1, 4 or 8 quotes with the same engine, separately or in one batch. |
| [Phoenix early redemption](https://godbolt.org/z/hEh6e54WP) | Vary the autocall level as a percentage of initial spot. Zero disables early redemption. |

Compare CPU times within one run. Each pair uses the same path count. Compaction can
change which draws reach each path, so these timings measure throughput at a fixed
workload. These charts use simd_mc v0.6.0 and Sobol v0.5.0. See the
[local and hosted timings](docs/explanation/benchmarks.md#quick-bench-on-v060).
CI runs the [examples](benchmarks/quickbench) against the current checkout.

## Quick start

Use GCC with libstdc++ on x86-64, C++23 and **OpenMP**, even for one worker.
Supported native SIMD targets are SSE2, AVX2 and AVX-512F. An AVX1-only
eight-lane build fails at compile time.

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

For Bazel, see [build without CMake](docs/how-to/build-with-bazel.md).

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
Sobol and OpenMP transitively and requires C++23. Set architecture flags on
your own target. For direct builds, pass `-fopenmp` when compiling and linking.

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

For a fixed seed and build, changing the worker count preserves all four
structured quote statistics. Run `./build/benchmark_structured_simd 100000 7 4`
to [compare one and four workers](docs/explanation/benchmarking.md) and check their results.

Fixed and net Phoenix pricing evaluate a known trajectory once when both
volatilities are zero. Those quotes report `EngineUsed::Deterministic` and
zero sampling error. The opt-in `structured::simd::price_phoenix_compact` uses
a different random stream and packs surviving paths between observations.
See [vectorised structured pricing](docs/explanation/vectorised-structured.md)
for numerical checks and precision limits.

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
  paths are checked against generated assembly. CI checks the structured demo
  for packed instructions and calls to scalar float math functions.
- **Validated against closed form.** Vanilla against Black-Scholes, barriers against the
  continuous-monitoring analytical price, knock-in via knock-in/knock-out parity, and the
  Brownian-bridge correction cutting discrete-monitoring error 9.1x.
- **Barrier batch measurement.** Eight compatible barrier quotes in one shared-path batch: 76.4 ms
  versus 694.5 ms as eight separate prices (9.1x). Details and caveats in
  [benchmark results](https://bsandham.github.io/simd_mc/explanation/benchmarks/).
- **Tests gate it.** CTest targets on GCC in CI, including a compile-only check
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
| [Historical structured comparison](docs/explanation/current-comparison.md) | pre-removal scalar and SIMD timings |
| [Vectorised structured pricing](docs/explanation/vectorised-structured.md) | SIMD scope, validation and implementation |
| [Structured benchmarks](docs/explanation/structured-benchmarks.md) | structured-product measurements and caveats |
| [FinancePy comparison](docs/explanation/financepy-benchmark.md) | independent rainbow comparison and timing |
| [Structured product pricing](docs/structured_products.md) | contracts, conventions and examples |
| [Phoenix lifecycle valuation](docs/phoenix-lifecycle.md) | dated fixings and seasoned valuation |
| [Production roadmap](docs/production-roadmap.md) | deployment gaps and acceptance criteria |
| [Add a model or payoff](https://bsandham.github.io/simd_mc/how-to/add-a-model-or-payoff/) | one struct, one method |
| [Literature](https://bsandham.github.io/simd_mc/explanation/literature/) | the papers behind the numerics |

## Contributing

Contributions are welcome on [Phoenix payment dates](https://github.com/bsandham/simd_mc/issues/9)
and [three-asset Rainbow pricing](https://github.com/bsandham/simd_mc/issues/10).
Each issue lists numerical checks and a benchmark to run. See the
[contribution guide](CONTRIBUTING.md) and [changelog](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
