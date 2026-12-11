# Literature

Papers and books this library's design leans on. If you are reviewing a claim
about the numerics or the compaction strategy, these are the references to check
it against.

## Discrete barrier correction

**[BGK97]** M. Broadie, P. Glasserman, and S. Kou. A continuity correction for
discrete barrier options. *Mathematical Finance*, 7(4):325–349, 1997.

The theory behind the discrete-monitoring bias documented in
[Benchmark results](benchmarks.md): shifting the barrier by a
`0.5826 * sigma * sqrt(dt)` term turns a discrete-monitoring price into its
continuous counterpart. Explains why the Monte Carlo prices sit consistently
*above* the analytical value.

**[ABR96]** L. Andersen and R. Brotherton-Ratcliffe. Exact exotics. *Risk*,
9(10):85–89, 1996.

The bridge-corrected monitoring technique implemented by
`barriers::DownAndOutBridge`.

## Monte Carlo

**[GIL08]** M. Giles. Multilevel Monte Carlo path simulation. *Operations
Research*, 56(3):607–617, 2008.

Hierarchical sampling and level-dependent strategy — the reason the engine keeps
its policy types separate from the sampling loop, rather than hard-coding a
single estimator.

**[JOS03]** M. Joshi. *C++ Design Patterns and Derivatives Pricing*. Cambridge
University Press, 2003.

Template-method structure for the Monte Carlo loop, strategy for the statistics
accumulator. The `MonteCarloEngine` follows this shape.

## SIMD and compaction

**[KRE15]** M. Kretz. Extending C++ for explicit data-parallel programming via
SIMD vector types. PhD thesis, Goethe University Frankfurt, 2015.

The design of `std::experimental::simd`, on which every hot path here is built.

**[KRE25]** M. Kretz. Merge data-parallel types from the Parallelism TS 2.
P1928R15, WG21, 2025.

The proposal that moves these types into `std::simd` for C++26. When it lands,
the `stdx::` alias in `simd_compat.hpp` is the single place to change.

**[LAN18]** H. Lang et al. Data blocks: hybrid OLTP and OLAP on compressed
storage. *SIGMOD*, 2018.

AVX-512 stream compaction in a database engine — the direct source of the
`VCOMPRESSPS` approach used by `compaction::Adaptive`.

**[ROG07]** D. Roger, U. Assarsson, and N. Holzschuch. Efficient stream reduction
on the GPU. *GPGPU Workshop*, 2007.

Warp-level compaction for rendering: the GPU analogue of the dead-lane problem
and the oldest statement of the compaction remedy.

**[JK08]** S. Joe and F. Y. Kuo. Constructing Sobol sequences with better
two-dimensional projections. *SIAM Journal on Scientific Computing*, 2008.

The [Sobol dependency](https://github.com/bsandham/sobol) uses their direction
numbers to construct the points used by the SIMD pricers.

## Reference prices

**[HAU07]** E. G. Haug. *The Complete Guide to Option Pricing Formulas*.
McGraw-Hill, 2nd edition, 2007.

Closed-form barrier formulas used as the analytical reference in the test suite
and benchmarks.

## Implementation references

- [QuantLib](https://www.quantlib.org/) — instrument/process/engine/payoff
  separation, and the analytical formulas the tests compare against.
- [MrDocs](https://github.com/cppalliance/mrdocs) — generates the
  [API reference](../api/index.html) from these headers.
- [Compiler Explorer](https://godbolt.org) — the assembly in
  [Assembly verification](assembly-verification.md) is produced by the same
  commands you can run there.
