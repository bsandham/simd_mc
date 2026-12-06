# Assembly verification

A performance claim about C++ is a claim about generated code. This page lists
every vectorisation claim the README makes and the command that checks it. Run
them yourself; they take seconds.

```bash
g++ -std=c++23 -O3 -march=native -fopenmp -S -I src src/main.cpp -o main.s

grep -c "call.*expf" main.s    # expect 0
grep -c "call.*logf" main.s    # expect 0
grep -c "call.*sinf" main.s    # expect 0
grep -c "call.*cosf" main.s    # expect 0
```

A non-zero count means the kernel was not inlined — usually because the compiler
replaced the polynomial with a libm call (`-ffast-math` off, or a different
`-march`), or because a `simd` operation was written as a scalar loop.

## What is verified

| Claim | Evidence in the assembly |
|:--|:--|
| Vectorised `exp()`, minimax polynomial | 8x `vfmadd`, `vcvttps2dq` + `vcvtdq2ps` for range reduction, `vpslld` + bit-cast for the 2^n reconstruction |
| Vectorised `log()`, IEEE 754 decomposition + `(m-1)/(m+1)` rational polynomial | `vpsrad` / `vpandd` / `vpord` exponent extraction, `vcvtdq2ps`, `vfmadd` chain |
| Vectorised `sincos()`, quadrant-based minimax | `vcvttps2dq` + `vpandd` quadrant reduction, masked `vmovaps` blend |
| Vectorised Philox-2x32-10 | `vpmuludq` + `vpxord` + `vpaddd` across the 10 rounds |
| Uniform draws skipped for discrete barriers | no uniform load on the non-bridge path (`if constexpr`) |
| SIMD step counter | `vpcmpd` + masked `vpsubd` + `vpcmpeqd` on an `IntV` register |
| Zero-cost bit reinterpretation | `__builtin_bit_cast` compiles to `ret` |
| SIMD floor | `vcvttps2dq` + `vcvtdq2ps` + masked `vsubps` |
| Numeric lane compaction | `vcompressps` on AVX-512, `vpermps` on AVX2, and immediate shuffles on SSE2. The forced-SSE2 `engine_invariants_sse2` test exercises all four-lane masks. |
| OpenMP threading with Chan's parallel Welford merge | per-worker chunk loop, no shared accumulator |
| Brownian-bridge correction is compile-time optional | bridge code absent from `DownAndOut`, present in `DownAndOutBridge` |
| Adaptive compaction threshold | threshold compare + branch around the shuffle |
| Welford variance | `vsubps`/`vfmadd` accumulate, no `x²` sum |
| Truncation detection | the `truncated` flag is a scalar after the lane loop, not a hot-path branch |

## Instruction breakdown (AVX2, 8-wide)

| Operation | Instruction(s) | Count | Scalar loops |
|:--|:--|:--:|:--:|
| GBM evolve: `drift + vol*Z` | `vfmadd132ps` | 1 | 0 |
| `exp()` Horner polynomial | `vfmadd132ps` / `vfmadd213ps` | 8 | 0 |
| `exp()` range reduction | `vcvttps2dq` + `vcvtdq2ps` | 2 | 0 |
| `exp()` 2^n reconstruction | `vpslld` + `__builtin_bit_cast` → `ret` | 1 | 0 |
| `log()` exponent extraction | `vpsrad` + `vpandd` + `vpord` | 3 | 0 |
| `log()` int-to-float | `vcvtdq2ps` | 1 | 0 |
| `log()` Horner polynomial | `vfmadd` chain | 4 | 0 |
| `sincos()` quadrant reduction | `vcvttps2dq` + `vpandd` | 2 | 0 |
| `sincos()` polynomials + blend | `vfmadd` + masked `vmovaps` | 10 | 0 |
| Barrier check: `spot > B` | `vcmpps` → k-register | 1 | 0 |
| Mask logic: `alive && survived` | `kandw` | 1 | 0 |
| Payoff: `max(S-K, 0)` | `vmaxps` | 1 | 0 |
| Step decrement | `vpcmpd` + masked `vpsubd` + `vpcmpeqd` | 3 | 0 |
| Philox RNG (10 Feistel rounds) | `vpmuludq` + `vpxord` + `vpaddd` | ~40 | 0 |
| `sqrt()` | `vsqrtps` | 1 | 0 |
| Bit reinterpretation | `__builtin_bit_cast` → `ret` | 0 | 0 |

## Structured engine

The vectorised structured path (`simd::price_phoenix` / `simd::price_rainbow` in
`structured/engine_simd.hpp`) reuses these kernels with one SIMD lane per path,
and its payoff state machine is masked selects rather than branches. Verify it
with the same greps (see [vectorised structured pricing](vectorised-structured.md)
for the full table and scope). These are smoke checks over the whole translation
unit, not proof that every hot-loop operation is vectorised: unrelated packed
instructions can satisfy them, and scalar lane loops need not call libm. Inspect
the relevant function bodies when changing validation or accumulation:

```bash
g++ -std=c++23 -O3 -march=native -ffast-math -S -Isrc examples/structured_simd.cpp -o /tmp/structured_simd.s
grep -c "call.*expf" /tmp/structured_simd.s    # 0
grep -c "call.*logf" /tmp/structured_simd.s    # 0
grep -c "call.*sinf" /tmp/structured_simd.s    # 0
grep -c "call.*cosf" /tmp/structured_simd.s    # 0
grep -c "vfmadd"     /tmp/structured_simd.s    # > 0
grep -c "vminps"     /tmp/structured_simd.s    # > 0
grep -c "vmaxps"     /tmp/structured_simd.s    # > 0
grep -c "vpxor"      /tmp/structured_simd.s    # > 0
```

For the 16-lane AVX-512 widening multiply in Philox:

```bash
g++ -std=c++23 -O3 -march=skylake-avx512 -ffast-math -S -Isrc examples/structured_simd.cpp -o /tmp/s.s
grep -c "vpmuludq.*zmm" /tmp/s.s    # equals the total vpmuludq count
```

There is no scalar fallback at any width. The 4-lane SSE2 baseline uses
`pmuludq` with 2 unpacks and 2 shuffles rather than a per-lane loop:

```bash
g++ -std=c++23 -O3 -march=x86-64 -ffast-math -S -Isrc examples/structured_simd.cpp -o /tmp/s4.s
sed -n '/one_uniform/,/^\\.LFE/p' /tmp/s4.s | grep -cE 'pmuludq'   # > 0
grep -cE '\b(imul|mulq)\b' /tmp/s4.s                                 # 0 in the RNG
```

Note that `-fsyntax-only` will **not** catch an intrinsic used above its ISA
baseline; that diagnostic only fires during code generation. Use `-c` when
checking a new width, which is what the `avx512_compile` and `philox_rng_sse2`
CTest targets do.

| Structured work | Instructions |
|:--|:--|
| Worst/best performance | `vminps` / `vmaxps` |
| Coupon / autocall / downside masks | `vcmpps` → `k`-register + `vblend` |
| Correlated GBM step | `vfmadd` + polynomial `exp` |
| Philox normal pairs | `vpmuludq` + `vpxor` |

## Keeping the claim honest

Two rules when you change a kernel:

1. **Re-run the greps.** A refactor that reintroduces `std::exp` on a SIMD type
   is silent: the code still compiles, the answer is still right, it is just
   eight times slower.
2. **Check the wide ISA compiles.** `ctest` includes an `avx512_compile` target
   that compiles the engine headers with `-march=skylake-avx512` on a host
   that may not support it, so the `VCOMPRESSPS` path cannot rot unnoticed.

Interleaved `simd` code is easy to read and easy to de-vectorise by accident. If
a helper takes a scalar `float`, everything downstream of it becomes scalar.

## Play with it without cloning anything

[This Compiler Explorer link](https://godbolt.org/z/xh97q4167) is the engine's hot loop —
one monitoring date for one register's worth of paths — written as plain C++ over an
array of lanes. The whole listing is **12 instructions**, and the compiler's own
vectoriser report is printed in the pane next to them:

```
barrier_step.cpp:28:23: optimized: loop vectorized using 64 byte vectors
```

| Source | Instructions |
|:--|:--|
| `spot[i] += shock` | `vaddps` |
| `spot[i] > barrier` | `vcmpps` → `k1` |
| `steps_left[i] = alive ? n - 1 : 0` | `vpaddd {...}{k1}{z}` |

Source: [`examples/barrier_step.cpp`](https://github.com/bsandham/simd_mc/blob/main/examples/barrier_step.cpp).
The flags the link uses:

```
-std=c++23 -O3 -march=znver4 -fopt-info-vec-optimized
-fno-asynchronous-unwind-tables -fno-stack-protector
```

`-fopt-info-vec-optimized` is the point: it makes GCC state, in the output pane, that it
vectorised the loop. The two `-fno-` flags only strip prologue noise from the listing.

### Why this file is a scalar loop and the library is not

`std::experimental::simd` code is *already* vectorised, so the auto-vectoriser has
nothing to say about it and `-fopt-info-vec` prints nothing. Worse, a copy of
`simd_exp()` has thirteen float coefficients, and x86 has no immediate operands for
floats, so the assembler emits a ~40-line `.LC` constant pool under the kernel — around
100 lines of listing where the vectorisation is hard to see at a glance.

So the link shows the same work from the compiler's side, where the evidence is a single
report line, and the explicit-SIMD kernels are covered the other way:

```bash
g++ -std=c++23 -O3 -march=native -fopenmp -S -I src src/main.cpp -o main.s
grep -c "call.*expf" main.s    # 0
```

plus CI, which builds [`examples/simd_exp.cpp`](https://github.com/bsandham/simd_mc/blob/main/examples/simd_exp.cpp)
with `-DSIMD_MC_VERIFY` and fails if the worst relative error against `std::exp` exceeds
`1e-6` (it measures 8.48e-08):

```bash
g++ -std=c++23 -O3 -march=native -DSIMD_MC_VERIFY examples/simd_exp.cpp -o /tmp/exp
/tmp/exp    # 8-wide exp(): worst relative error 8.48e-08
```
