# Interactive benchmarks

Open a Quick Bench chart in Compiler Explorer and edit the `Arg` values to rerun it.
Try adding `->Arg(95)` to both curves in the first example.

| Benchmark | What changes |
|---|---|
| [Fixed lanes vs compaction](https://godbolt.org/z/e8eq14bfY) | Move the highest barrier from 50 to 98 with spot at 100. When does refilling lanes pay off? |
| [Separate vs shared paths](https://godbolt.org/z/v684a7eP3) | Price 1, 4 or 8 quotes with the same engine, separately or in one batch. |
| [Phoenix early redemption](https://godbolt.org/z/hEh6e54WP) | Vary the autocall level as a percentage of initial spot. Zero disables early redemption. |

Compare CPU times within one run. Each pair uses the same path count. Compaction can
change which draws reach each path, so these timings measure throughput at a fixed
workload. These charts use simd_mc v0.6.0 and Sobol v0.5.0. See the
[local and hosted timings](benchmarks.md#quick-bench-on-v060).
CI runs the [examples](https://github.com/bsandham/simd_mc/tree/main/benchmarks/quickbench) against the current checkout.

