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

[`examples/simd_exp.cpp`](https://github.com/bsandham/simd_mc/blob/main/examples/simd_exp.cpp)
is a self-contained copy of `simd_mc::simd_exp` — the kernel that runs once per Monte
Carlo step, per register of paths — with no library headers to include. It is the same
source as [this Compiler Explorer link](https://godbolt.org/z/74joe4Yj5), so you can
read the assembly next to the code it came from:

| In the assembly | Count |
|:--|:--|
| `vfmadd` Horner chain | 7 |
| `vcvttps2dq` + `vcvtdq2ps` range reduction | 2 + 2 |
| `vpslld` exponent construction | 1 |
| `call expf` | 0 |

The program prints its own worst relative error against `std::exp` (about `9e-08`
in `float`), which is the shortest demonstration that a hand-written polynomial is
both vectorised and accurate. Note the inputs are loaded from a `volatile` array:
without that the compiler folds the whole kernel into constants and you would be
looking at an empty assembly pane.

The two `exp` calls still visible in that listing belong to `main` — the `std::exp`
reference values it prints. The kernel itself makes none; that is the whole point of
the polynomial.
