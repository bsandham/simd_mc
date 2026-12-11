# Build without CMake

CMake is the reference build, but the library is header-only and the source tree
needs no code generation, so a second build system costs two small files. If your
project is already Bazel-based, you can depend on `simd_mc` without shelling out
to CMake for a header-only dependency.

Verified on Bazel 9.3.3 / GCC 14 (Linux x86-64): the command below runs the
native test suites, including the Sobol RNG tests.

## Files

| File | Purpose |
|:--|:--|
| `MODULE.bazel` | module name, `rules_cc`, and the Sobol module dependency |
| `BUILD.bazel` | `cc_library` for the headers, `cc_binary` for the demo, one `cc_test` per suite |
| `.bazelrc` | the compiler flags, mirroring the CMake interface target |
| `.bazelversion` | pins the Bazel version so CI and contributors agree |

## Commands

```bash
# Use a Sobol checkout or the source archive from a Sobol release.
bazel test //... --override_module=simd_mc_sobol=/path/to/sobol
bazel build //:main --override_module=simd_mc_sobol=/path/to/sobol
```

`bazel run //:main` with the same override works too — it is the same demo binary as `build/main`.

## Why the flags live in `.bazelrc`

`copts` on a `cc_library` do not propagate to dependents, so `-std=c++23` would
have to be repeated on every target that includes the headers. Putting the flags
in `.bazelrc` keeps one list, and it stays next to the CMake list it has to match:

```
build --cxxopt=-std=c++23
build --copt=-O3 -march=native -ffast-math -fopenmp
build --linkopt=-fopenmp
```

If you change the CMake interface flags, change `.bazelrc` in the same commit.
The tests are the thing that catches drift: a missed `-std=c++23` fails to parse
the concepts immediately.

## Using it as a dependency

With Bzlmod, point your `MODULE.bazel` at this repository:

```python
bazel_dep(name = "simd_mc", version = "0.1.0")
git_override(
    module_name = "simd_mc",
    remote = "https://github.com/bsandham/simd_mc.git",
    commit = "<sha>",
)
```

then depend on `@simd_mc//:simd_mc`. The `includes = ["src"]` attribute makes
`#include <simd_mc/simd_mc.hpp>` resolve without extra include paths. Until Sobol is available in a Bazel registry, supply it from your root module:

```python
local_path_override(
    module_name = "simd_mc_sobol",
    path = "/path/to/sobol",
)
```

The override can point to a checkout or an extracted release source archive.

`-march=native` is part of the flag set. If you ship binaries built with this
module to other machines, override it in your own `.bazelrc` — the portable
compaction fallback is selected automatically when `VCOMPRESSPS` is unavailable.

## What is not wired up

The benchmark binaries and `benchmark_sustained` exist only in the CMake build.
They are developer tools, not part of the library contract, and adding them to
`BUILD.bazel` would mean duplicating CMake-only behaviour (Windows affinity
probing) for no user benefit. `bazel build //:main` plus `bazel test //...` is the
supported Bazel surface.
