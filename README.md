# simd_mc

[![CI](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/simd_mc/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/simd_mc/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/simd_mc/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![GCC 11+](https://img.shields.io/badge/GCC-11%2B-blue.svg)](https://gcc.gnu.org/projects/cxx-status.html)

**Stream-compacting barrier-option Monte Carlo in C++23 `std::experimental::simd`.**
Header-only, no dependencies beyond a C++23 standard library and optionally OpenMP.

A knock-out barrier option dies the moment its path touches the barrier — but in a
SIMD Monte Carlo that dead path keeps occupying its lane. At a barrier 5% below spot
over 252 daily steps, lane utilisation decays to 25–45% mid-simulation. This library
compacts survivors to the left of the register each step and refills the vacated
lanes with fresh paths, holding utilisation above 90%.

```
before:  [LIVE] [DEAD] [LIVE] [DEAD] [LIVE] [DEAD] [DEAD] [LIVE]
after:   [LIVE] [LIVE] [LIVE] [LIVE] [NEW]  [NEW]  [NEW]  [NEW]
```

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # 6 targets, seconds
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
`std::experimental::simd`), `-std=c++23`, x86-64. Bazel users: `bazel test //...`,
see [build without CMake](https://bsandham.github.io/simd_mc/how-to/build-with-bazel/).

## Why believe the numbers

- **[Assembly-verified kernels.](https://bsandham.github.io/simd_mc/explanation/assembly-verification/)**
  Vectorised `exp`, `log`, `sincos`, Philox, the SIMD step counter and both compaction
  paths are checked against generated assembly — no `call expf` survives. Every claim
  comes with the `grep` that checks it.
- **Validated against closed form.** Vanilla against Black-Scholes, barriers against the
  continuous-monitoring analytical price, knock-in via put-call parity, and the
  Brownian-bridge correction cutting discrete-monitoring error 9.1x.
- **Measured, not asserted.** Eight compatible quotes in one shared-path batch: 76.4 ms
  versus 694.5 ms as eight separate prices (9.1x). Details and caveats in
  [benchmark results](https://bsandham.github.io/simd_mc/explanation/benchmarks/).
- **Tests gate it.** Six CTest targets on GCC 14 in CI, including a compile-only check
  of the AVX-512 path on hosts that cannot run it.

| Feature | Verified in assembly |
|:--|:--:|
| `exp()` / `log()` / `sincos()` minimax polynomials | yes |
| Philox-2x32-10 vectorised RNG | `vpmuludq` + `vpxord` |
| AVX-512 `VCOMPRESSPS`, table-driven AVX2 fallback | yes |
| SIMD step counter (`IntV`) | `vpcmpd` + masked `vpsubd` |
| Brownian bridge as a compile-time toggle | `if constexpr`, compiles to nothing |
| Welford variance + Chan's parallel merge | yes |
| OpenMP scaling, 1 → 4 fixed cores | 3.97x |

## Read the assembly first

[`simd_exp()`](https://godbolt.org/z/djxbcG8Yb) is the kernel that runs once per
Monte Carlo step, per register of paths. Both links open with the listing's
directives, labels and library code filtered out, so the pane is ~35 lines of
instructions and nothing else — no `.LC` constant dumps, no framing. The filters
are part of the link; switch them off and you get the 107-line listing instead.

| Target | Listing | What changes |
|:--|:--|:--|
| [AVX-512 `-march=znver4`](https://godbolt.org/z/djxbcG8Yb) | ~35 lines | 7 `vfmadd`; constants fold into the operands as `{1to16}`; the masked subtract uses `k1` |
| [AVX2 `-mavx2 -mfma`](https://godbolt.org/z/f5PG3q1e8) | ~42 lines | the same 7 `vfmadd`; every float constant is its own `vbroadcastss`; the masked subtract becomes `vcmpps` + `vblendvps` |

Both compile clean, and neither calls `expf`. Source:
[`examples/simd_exp.cpp`](examples/simd_exp.cpp).

## Documentation

| | |
|:--|:--|
| [Getting started](https://bsandham.github.io/simd_mc/tutorials/getting-started/) | build, test, price a contract |
| [The dead lane problem](https://bsandham.github.io/simd_mc/explanation/dead-lanes/) | why compaction is worth the shuffle |
| [Architecture](https://bsandham.github.io/simd_mc/explanation/architecture/) | the six policy concepts, the data flow |
| [API overview](https://bsandham.github.io/simd_mc/reference/api/) | entry points, config, result fields |
| [Generated C++ reference](https://bsandham.github.io/simd_mc/api/) | every symbol, from clang (MrDocs) |
| [Run the benchmarks](https://bsandham.github.io/simd_mc/how-to/run-the-benchmarks/) | reproduce every table |
| [Add a model or payoff](https://bsandham.github.io/simd_mc/how-to/add-a-model-or-payoff/) | one struct, one method |
| [Literature](https://bsandham.github.io/simd_mc/explanation/literature/) | the papers behind the numerics |

## Contributing

Bug reports, new policies and benchmark results on other hardware are all welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md). Release history: [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
