# Run the benchmarks

Five benchmark binaries ship with the repository. All of them print a
human-readable summary and, where relevant, write CSV alongside it. Build them
with the normal CMake flow:

Install [Sobol](https://github.com/bsandham/sobol#install-and-consume) and set `CMAKE_PREFIX_PATH` to its installation prefix if needed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Timings depend on the machine. CI has no performance thresholds. See
[Benchmark results](../explanation/benchmarks.md) for reference measurements.

## Quick Bench

Run the [interactive comparisons](https://github.com/bsandham/simd_mc#interactive-benchmarks)
in Compiler Explorer. The links pin the headers by commit. To run the same example
against your checkout, install Google Benchmark (`libbenchmark-dev` on Ubuntu)
and use the following command on an AVX2/FMA host.

```bash
g++ -std=c++23 -O3 -mavx2 -mfma -Isrc -I"$CMAKE_PREFIX_PATH/include" \
    benchmarks/quickbench/barrier.cpp -lbenchmark -pthread -o /tmp/barrier
/tmp/barrier
```

Replace `barrier.cpp` with `batch.cpp` or `phoenix.cpp` for the other comparisons.

## `basic_barrier`

The smallest end-to-end run: a discrete down-and-out call, printed with its
standard error and lane utilisation. Use it to sanity-check a new machine before
trusting any of the other numbers.

```bash
./build/basic_barrier
```

## `benchmark_crossover` and `benchmark_threshold`

`benchmark_crossover` sweeps scalar against SIMD execution to show where
vectorisation starts to pay. `benchmark_threshold` sweeps the adaptive
compaction threshold — the lane count at which compaction stops being worth its
shuffle cost. Both are sweeps of the same pricing core and print a table you can
diff against the committed one.

```bash
./build/benchmark_crossover
./build/benchmark_threshold
```

## `benchmark_optimisations`

The workload benchmark used for the headline numbers in the README: eight
compatible quotes priced in one shared-path batch versus eight separate prices,
plus the single-quote and bridge-corrected cases. Run it before quoting a
speedup for a different contract — the shared-path win depends on how many
quotes can share a monitoring grid.

```bash
./build/benchmark_optimisations
```

## `benchmark_sustained`

Latency under continuous load with a fixed number of worker threads, one worker
pinned per physical core. It exists because a single fast run says nothing about
a service that prices the same contract all day.

```bash
./build/benchmark_sustained <cores> <seconds> <output_prefix> single|all
```

The output directory must already exist. Each scenario warms up for three
seconds and then issues sequential requests for the requested duration, covering
the whole pricing call (worker dispatch and reduction included). The harness
verifies path counts, finite statistics, lane counters and reproducibility after
every timed request, and it fails loudly rather than reporting a median built on
bad samples.

**Platform note.** Core selection and thread pinning use Windows APIs
(`GetLogicalProcessorInformationEx`, `SetThreadAffinityMask`). The file compiles
on Linux, but the pinning and hybrid-core selection are compiled out there, so
the core-count argument no longer constrains where the work runs. Use it on
Windows when the numbers need to be comparable to the committed ones.

```powershell
cmake --build out/build/GCC-Release --target benchmark_sustained -j 4
New-Item -ItemType Directory -Force out/analysis
out/build/GCC-Release/benchmark_sustained.exe 1 60 out/analysis/sustained_1core all
out/build/GCC-Release/benchmark_sustained.exe 2 60 out/analysis/sustained_2core all
out/build/GCC-Release/benchmark_sustained.exe 4 60 out/analysis/sustained_4core all
```

Run those sequentially, with no builds or other benchmarks in flight.

## Reporting a number

Include: CPU model, `native_simd<float>::size()`, compiler version, the exact
flags, path count, step count and thread count. Almost every implausible claim
about this library traces back to one of those being different from what the
reader assumed.
