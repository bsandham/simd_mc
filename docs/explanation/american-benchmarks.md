# American CRR benchmark against QuantLib

This measures native C++ `price_american` and QuantLib's `BinomialVanillaEngine<CoxRossRubinstein>` with the same number of exercise steps. Each engine uses its own finite-step probability formula, so the results compare latency at equal step counts.

## Method

The machine was a virtualized 13th Gen Intel Core i5-13420H with AVX2, using Ubuntu g++ 14.2.0, QuantLib 1.33 (Ubuntu packages `libquantlib0-dev` and `libquantlib0v5`, version `1.33-1`) and Boost 1.83. The harness uses `-O3 -march=native -ffast-math`, consistent with this project's CMake optimization flags. The installed QuantLib library is prebuilt; its build flags are not controlled by this harness. On this x86 build, linking with `-ffast-math` enables flush-to-zero and denormals-are-zero for the process, affecting both implementations.

Spot is 100, continuously compounded rate is 5%, continuous dividend yield is 3%, volatility is 20%, and expiry is one year (365 days using Actual/365 Fixed). The four contracts are at- and in-the-money calls and puts. Both engines check exercise on each grid date. The benchmark constructs the QuantLib process and instrument before timing. Each timed iteration calls `recalculate()` and `NPV()` for a fresh valuation, including tree construction and QuantLib's standard Greeks. Each `price_american` call allocates and builds its lattice and returns the price.

After a warmup, measurements alternate order on logical CPU 2 using `steady_clock`. The harness takes 101 samples at 100 steps, 51 at 1,000, and 31 at 4,000. Percentiles are sorted samples at index `floor(q * (n - 1))`. Times are in microseconds and speedup divides the QuantLib median by the simd_mc median. Shared-machine load and compiler or library choices can change these results.

| Type | Strike | Steps | simd_mc price | QuantLib price | simd_mc p50 / p95 (µs) | QuantLib p50 / p95 (µs) | p50 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| call | 100 | 100 | 8.63353211 | 8.63345736 | 1.52 / 2.27 | 42.30 / 87.29 | 27.9× |
| call | 80 | 100 | 21.88798973 | 21.88787639 | 1.95 / 2.63 | 60.38 / 76.39 | 31.0× |
| put | 100 | 100 | 6.96205190 | 6.96209460 | 1.48 / 1.61 | 39.40 / 49.42 | 26.6× |
| put | 120 | 100 | 20.79194303 | 20.79198386 | 1.48 / 1.77 | 39.27 / 47.59 | 26.6× |
| call | 100 | 1000 | 8.65083175 | 8.65082428 | 105.97 / 175.38 | 3231.71 / 4268.54 | 30.5× |
| call | 80 | 1000 | 21.88347946 | 21.88346813 | 110.45 / 144.89 | 2896.22 / 4026.96 | 26.2× |
| put | 100 | 1000 | 6.97185860 | 6.97186290 | 109.56 / 193.75 | 3060.97 / 3770.11 | 27.9× |
| put | 120 | 1000 | 20.78652760 | 20.78653172 | 103.60 / 126.07 | 2922.08 / 4297.17 | 28.2× |
| call | 100 | 4000 | 8.65227519 | 8.65227332 | 1564.44 / 1936.89 | 46041.00 / 51586.88 | 29.4× |
| call | 80 | 4000 | 21.88313688 | 21.88313404 | 1541.41 / 2157.89 | 51587.24 / 58233.46 | 33.5× |
| put | 100 | 4000 | 6.97266161 | 6.97266269 | 1564.73 / 2227.14 | 47601.77 / 51461.78 | 30.4× |
| put | 120 | 4000 | 20.78588205 | 20.78588308 | 1557.99 / 2593.85 | 48083.74 / 53319.79 | 30.9× |

The largest absolute price difference was 0.000114 at 100 steps, falling to 0.0000114 at 1,000 steps and 0.00000284 at 4,000 steps. simd_mc uses the textbook risk-neutral probability based on `(exp((r-q)dt) - d)/(u-d)`. QuantLib's finite-step formula uses log drift. [QuantLib 1.33 probability calculation](https://github.com/lballabio/QuantLib/blob/v1.33/ql/methods/lattices/binomialtree.cpp#L31-L42)

A fresh build and repeat run reproduced all printed prices. Median latencies for both libraries were roughly twice those in the table. The per-contract ratios were 26.0–27.2× at 100 steps, 29.0–29.6× at 1,000, and 30.4–30.6× at 4,000.

## What contributes to the speed

simd_mc updates four double-precision nodes at once on AVX2, reuses stock and option buffers in place, and advances stock values by multiplication while rolling back the tree. The QuantLib 1.33 exercise path constructs a row grid and evaluates `exp` for each node. [QuantLib grid construction](https://github.com/lballabio/QuantLib/blob/v1.33/ql/methods/lattices/lattice1d.hpp#L37-L42) · [QuantLib stock value calculation](https://github.com/lballabio/QuantLib/blob/v1.33/ql/methods/lattices/binomialtree.hpp#L82-L85)

In a separate run, a temporary copy of the simd_mc header used a one-lane SIMD ABI and compiled with `-fno-tree-vectorize` and `-ffast-math`. At 1,000 steps it took 336–339 µs median versus 104–110 µs for native SIMD. At 4,000 it took 5.37–5.46 ms versus 1.54–1.56 ms. The sequential runs suggest a **3.1–3.5×** gain from packed execution on this host.

Floating-point mode also matters. In an earlier run without `-ffast-math`, the 4,000-step calls took 4.27–4.47 ms and puts 1.97–2.00 ms. Enabling x86 FTZ/DAZ at entry in that build gave about 1.54 ms for both calls and puts. Handling subnormal values accounted for the slowdown in those runs.

## Reproduce

With QuantLib development headers and library installed, from the repository root:

```sh
g++ -O3 -DNDEBUG -march=native -ffast-math -std=c++20 -Isrc \
  benchmarks/american_quantlib.cpp -lQuantLib -o /tmp/american_quantlib
taskset -c 2 /tmp/american_quantlib
```

Use an available logical CPU in place of `2`. Add appropriate `-I`, `-L`, and runtime library paths if QuantLib is installed outside the system paths. Preserve the CSV output for the full precision and sample counts.

To reproduce the one-lane experiment without changing the repository, create a temporary header copy and compile the same driver:

```sh
mkdir -p /tmp/american_scalar
cp -a src/simd_mc /tmp/american_scalar/
sed -i 's/std::experimental::native_simd<double>/std::experimental::simd<double, std::experimental::simd_abi::scalar>/' \
  /tmp/american_scalar/simd_mc/lattice/american.hpp
g++ -O3 -DNDEBUG -march=native -ffast-math -fno-tree-vectorize -std=c++20 \
  -I/tmp/american_scalar -Isrc benchmarks/american_quantlib.cpp \
  -lQuantLib -o /tmp/american_quantlib_scalar
taskset -c 2 /tmp/american_quantlib_scalar
```
