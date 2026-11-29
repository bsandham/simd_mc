// One monitoring date for one register's worth of barrier-option paths.
//
// This is the hot loop of simd_mc written as plain C++ over an array of lanes:
// evolve the spot, knock the path out if it touches the barrier, and drop its
// remaining step counter. Compiled with -O3 -march=znver4 the whole loop is 12
// instructions and GCC's vectoriser says so itself:
//
//   g++ -std=c++23 -O3 -march=znver4 -fopt-info-vec-optimized \
//       -fno-asynchronous-unwind-tables -fno-stack-protector \
//       -S examples/barrier_step.cpp -o -
//   barrier_step.cpp:19:5: optimized: loop vectorized using 64 byte vectors
//
// The library's own kernels are written with std::experimental::simd directly
// (see src/simd_mc/core/simd_compat.hpp); this file exists to show the same
// work vectorising from the compiler's side, in a listing you can read.
#include <cstdint>

#if defined(__AVX512F__)
inline constexpr int WIDTH = 16;   // zmm
#else
inline constexpr int WIDTH = 8;    // ymm
#endif

void monitor_step(float* __restrict__ spot,
                  std::int32_t* __restrict__ steps_left,
                  float shock, float barrier)
{
    for (int i = 0; i < WIDTH; ++i) {
        spot[i] += shock;                                   // vaddps
        const bool alive = spot[i] > barrier;               // vcmpps
        steps_left[i] = alive ? steps_left[i] - 1 : 0;      // vpaddd{k}{z}
    }
}
