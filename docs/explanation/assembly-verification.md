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
| AVX-512 `VCOMPRESSPS` and table-driven AVX2 compaction | `vcompressps` with AVX-512; `vpermps` with a load-time permutation table on AVX2 |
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

## Keeping the claim honest

Two rules when you change a kernel:

1. **Re-run the greps.** A refactor that reintroduces `std::exp` on a SIMD type
   is silent: the code still compiles, the answer is still right, it is just
   eight times slower.
2. **Check the wide ISA compiles.** `ctest` includes an `avx512_compile` target
   that syntax-checks the engine headers with `-march=skylake-avx512` on a host
   that may not support it, so the `VCOMPRESSPS` path cannot rot unnoticed.

Interleaved `simd` code is easy to read and easy to de-vectorise by accident. If
a helper takes a scalar `float`, everything downstream of it becomes scalar.

## Play with it without cloning anything

[`examples/barrier_step.cpp`](https://github.com/bsandham/simd_mc/blob/main/examples/barrier_step.cpp)
is the per-date bookkeeping from `monte_carlo_engine.hpp` in its own file: advance the
register, test the barrier, decrement the step counter where the path is still alive,
report finished lanes. [This Compiler Explorer link](https://godbolt.org/z/5o4e18YTz)
opens on the whole thing — **37 lines**, no filters needed, and the loop body is the
engine's hot path:

| Source | Instructions |
|:--|:--|
| `spot += shock` | `vaddps` |
| `alive &= spot > barrier` | `vcmpps` + `kandw` |
| `steps_left -= 1` where alive | `vpcmpd` + masked `vpsubd` |
| `finished = steps_left == 0` | `vptestnmd` + `kandw` |

One packed instruction per source line, no scalar loop over lanes, and nothing else to
scroll past. The listing is small because the file has no float literals at all: every
constant is an integer immediate (`2`, `90`, `1`, `0`) or a runtime value, so there is
no `.LC` constant pool. That is the reason this example exists in this shape and
`simd_exp` does not — see below.

Build it with the flags the link uses:

```
-std=c++23 -O3 -march=znver4 -fno-asynchronous-unwind-tables -fno-unwind-tables
-fno-ident -fno-stack-protector -fcf-protection=none -mno-vzeroupper
-falign-loops=1 -falign-functions=1
```

Everything after `-O3` only strips prologue, alignment and section noise from the
listing; none of it changes the vectorisation. `-march=znver4` is pinned so the listing
does not depend on whichever host Compiler Explorer happens to schedule.

## Why `simd_exp` is not a link

`examples/simd_exp.cpp` is the same kind of extract — a self-contained copy of the
vectorised `exp` — and it vectorises just as cleanly: 7 `vfmadd`, `vcvttps2dq` range
reduction, `vpslld` for `2^n`, no `call expf`. But it has thirteen float coefficients,
and x86 has no immediate operands for floats, so the assembler emits a ~40-line `.LC`
constant pool underneath it. The listing is 107 lines even after every cleaning flag,
which is well past the point where a reader can see the vectorisation at a glance.
Rather than ship a link whose main content is a constant dump, verify that kernel with
`grep` instead:

```bash
g++ -std=c++23 -O3 -march=native -fopenmp -S -I src src/main.cpp -o main.s
grep -c "call.*expf" main.s    # 0
```

Its accuracy is checked in CI, which builds the file with `-DSIMD_MC_VERIFY` and fails
if the worst relative error against `std::exp` exceeds `1e-6`:

```bash
g++ -std=c++23 -O3 -march=native -DSIMD_MC_VERIFY examples/simd_exp.cpp -o /tmp/exp
/tmp/exp    # 8-wide exp(): worst relative error 8.48e-08
```

**Why no `-fopt-info-vec` report?** Because there is nothing for it to report: this is
explicit SIMD. The auto-vectoriser is not involved, so `-fopt-info-vec-optimized`
prints nothing for either example. The instruction mix *is* the evidence.
