# Changelog

Prose release notes. The numerical results behind each change live in
[docs/explanation/benchmarks.md](docs/explanation/benchmarks.md).

## v0.6.0

### Changed

- Depend on Sobol v0.5.0: repeated Owen lookups use prepared byte tables, and
  scramble matrices are built only for the requested dimensions while padded
  strides remain zero for vector loads. LinearMatrixShift preparation defers
  the upper 16 directions until a path requires them; for larger schedules
  with multiple workers, `replicate` can prepare up to eight upcoming LMS
  nets together, while pricing callbacks are still invoked sequentially in
  seed order (including stateful or nested callbacks) and a single worker
  prepares its net directly. Seeded LinearMatrixShift draws on padded
  lanes change; no public API changed.

- SIMD pricing uses digitally shifted Sobol draws. CMake uses an installed
  Sobol package, and Bazel supports a local module override. The normal kernel
  folds the Box–Muller angle directly from the Sobol coordinate. Seeded SIMD
  prices can change.

- Eligible fixed-width SIMD Phoenix pricing skips completed quotes and ends a
  block once every quote completes, retaining known deferred cashflows. A quote
  that calls after the first observation can make a monthly schedule 8.6x
  cheaper on this host; shared sheets improve by 19% to 50%, and workloads whose
  quotes never finish change by a few percent. Product authors can reuse the
  same rule through the
  [block termination guide](docs/how-to/add-a-model-or-payoff.md#skip-finished-structured-product-quotes);
  the measurements are in
  [structured benchmark results](docs/explanation/structured-benchmarks.md#skipping-finished-quotes).

- **Breaking change.** Default structured pricing, delta and lifecycle calls
  require two-asset built-ins, matching schedules and representable inputs.
  They propagate errors without retrying. The scalar pricing engine and its
  price, delta and lifecycle APIs have been removed. Custom structured products
  and heterogeneous schedules are no longer supported. Fixed and
  net Phoenix quotes with two deterministic legs report `EngineUsed::Deterministic`.
- Pricing builds require OpenMP. Native compaction supports SSE2, AVX2 and
  AVX-512F. Unsupported SIMD widths fail at compile time.
- Custom barriers must declare `uses_uniforms`. The builder requires
  `validate()` on barriers and payoffs and `initially_alive(spot)` on barriers.
  Compaction policies must accept `maybe_compact(lanes, clear_tail)`.
- Extreme batch log returns use packed double arithmetic. Zero-volatility
  bridge knock-ins evaluate the known crossing directly.
- Discrete barrier batches evaluate terminal payoffs, portfolio weights, and
  per-lane moments in SIMD and reuse serial result storage. The GBM engine
  reduces per-step lane bookkeeping. Compaction keeps AVX-512 lane order in
  registers, uses a smaller AVX2 permutation table, and uses SSE2 shuffles
  for four-lane numeric data. Compact Phoenix pricing packs surviving paths
  in place.

### Added

- Optional scheduled autocall premiums and buffered maturity principal for
  Phoenix notes, supported by fixed and compact pricing.
- Opt-in `price_batch_compact` reuses SIMD lanes once all discrete barrier
  quotes on a shared path have knocked out. It preserves covariance-aware
  weighted portfolios and reports batch-level work counters; its random stream
  differs from `price_batch`.

- Discrete zero-rebate double knock-outs and `price_knock_in` parity pricing for
  GBM European calls and puts using single or discrete double knock-outs.
- Opt-in `structured::simd::price_phoenix_compact` packs surviving paths between
  observations, removing each path once all of its quotes terminate, for eligible
  two-asset shared-schedule sheets. It uses a separate random stream; the standard route remains available.

- Single-asset American vanilla call and put pricing with a CRR GBM lattice.
- Shared-path GBM pricing for supported Phoenix notes and rainbow options, with
  paired quote-difference errors and finite-bump spot delta. Dated Phoenix
  valuation replays historical fixings and separates known unpaid cashflows.
  See [structured pricing](docs/structured_products.md), [lifecycle valuation](docs/phoenix-lifecycle.md)
  and [benchmark results](docs/explanation/structured-benchmarks.md).
- Vectorised structured pricing (`simd::price_phoenix` / `simd::price_rainbow`,
  header `simd_mc/structured/engine_simd.hpp`): two-asset sheets sharing a
  schedule use one SIMD lane per path and masked Phoenix/rainbow state machines.
  The path loop has assembly checks for scalar libm calls.
  OpenMP across blocks of paths, with per-block RNG streams so results are
  bit-identical for any worker count. See
  [vectorised structured pricing](docs/explanation/vectorised-structured.md).
- Structured benchmark harness `benchmarks/benchmark_structured_simd.cpp`:
  compares worker counts, reports timings and checks that seeded statistics
  agree. See [how to benchmark](docs/explanation/benchmarking.md).
- CMake package installation and the `simd_mc::simd_mc` imported target.

- `simd_mc::analytic` (header `simd_mc/analytic/barrier.hpp`): closed forms for
  continuously monitored down-and-out calls and puts and up-and-out calls.
  The down-and-out call also has a BGK shifted-barrier approximation for
  discrete monitoring. Covered by
  `test_analytic`, which checks it against the Monte Carlo engine in units of the
  engine's own standard error.

### Documentation and tooling

- Documentation site (ProperDocs with Material for MkDocs) published to
  <https://bsandham.github.io/simd_mc/>, with a C++ API reference generated from the
  headers by MrDocs.
- README cut to a landing page; the assembly tables, benchmark results, design notes
  and literature moved into the site, where each claim sits next to the command that
  checks it.
- GitHub Actions: a CI workflow that builds and runs the test suite under both CMake
  and Bazel, and a docs workflow that deploys the site to GitHub Pages.
- Bazel build (`MODULE.bazel`, `BUILD.bazel`, `.bazelrc`) for the header-only library
  and all five test binaries.
- `CONTRIBUTING.md`.

### Fixed

- The RNG's 32-bit widening multiply now has an AVX-512 case (`vpmuludq` on `zmm`
  with a mask blend) and an SSE2 case, instead of falling back to a scalar
  per-lane loop. No supported vector width is scalar any more: a width without
  an implementation fails to compile instead of degrading silently.
- The RNG's `uint32` to `(0,1)` conversion no longer loops over lanes with a
  per-element cast; it uses the IEEE mantissa directly in four vector ops and no
  longer depends on how libstdc++ implements the unsigned cast.
- `avx512_compile` now performs a real compile (`-c`) instead of
  `-fsyntax-only`, which does not diagnose an intrinsic used above its ISA
  baseline. The RNG test also builds and runs at the four-lane SSE2 baseline.

- Release builds defined `NDEBUG`, which turned the assertion-based test binaries into
  no-ops. Test targets now compile with `-UNDEBUG`, so `ctest` on a Release build
  actually checks something.

## 2026-11 — shared-path batches

- `price_batch()` prices compatible discrete barrier quotes on shared SIMD paths, with
  optional portfolio weights whose standard error includes the covariance between
  quotes. Eight quotes at 100k paths / 252 steps: 76.4 ms versus 694.5 ms as eight
  separate prices.
- `benchmark_sustained` measures per-request latency on fixed physical cores under
  continuous load, and fails rather than reporting a median built on invalid samples.
- `price_conditional_last_step()` added as an opt-in estimator; it lost to the default
  on the measured workloads and remains opt-in.
- Truncation detection (`result.truncated`) when the requested path count cannot be met.

## Earlier

- Stream compaction with AVX-512 `VCOMPRESSPS`, a table-driven AVX2 permutation, and a
  portable fallback; antithetic refill of recovered lanes; adaptive compaction
  threshold.
- Vectorised `exp`, `log`, `sincos`, random draws, `floor`, and a SIMD step counter.
- Brownian bridge barrier correction as a compile-time policy, cutting
  discrete-monitoring error 9.1x at B=85.
- OpenMP parallelism with Chan's parallel Welford merge.
