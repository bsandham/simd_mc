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
| [Interactive benchmarks](docs/explanation/interactive-benchmarks.md) | Quick Bench charts to rerun in Compiler Explorer |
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
