# Changelog

Prose release notes. The numerical results behind each change live in
[docs/explanation/benchmarks.md](docs/explanation/benchmarks.md).

## Unreleased

### Added

- `simd_mc::analytic` (header `simd_mc/analytic/barrier.hpp`): a closed-form
  down-and-out call for continuous monitoring, and a BGK shifted-barrier
  approximation for discretely monitored contracts, so a caller can skip the
  simulation when the discreteness correction is immaterial. Covered by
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
- Vectorised `exp`, `log`, `sincos`, Philox-2x32-10, `floor`, and a SIMD step counter.
- Brownian bridge barrier correction as a compile-time policy, cutting
  discrete-monitoring error 9.1x at B=85.
- OpenMP parallelism with Chan's parallel Welford merge.
