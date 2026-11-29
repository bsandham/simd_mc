// simd_exp(): one register of Monte Carlo paths exponentiated in place.
//
// This is the kernel from src/simd_mc/core/simd_compat.hpp with the library
// stripped away, so the generated code is all there is to read.
//
//   n = floor(x/ln2 + 0.5)        vmaxps, vminps, vfmadd, vcvttps2dq, vcvtdq2ps
//   r = x - n*ln2 (hi/lo split)   vfmsub chain
//   exp(r) = Horner, degree 6     6x vfmadd
//   2^n built from the exponent   vpaddd, vpslld, free bit_cast
//
// Two Compiler Explorer links, same source:
//   AVX2      -mavx2 -mfma
//   AVX-512   -march=znver4          (constants fold into the operands, {1to16})
//
// Add -DSIMD_MC_VERIFY to check the answer against std::exp:
//   g++ -std=c++23 -O3 -march=native -DSIMD_MC_VERIFY examples/simd_exp.cpp
#include <experimental/simd>

namespace stdx = std::experimental;
using V  = stdx::native_simd<float>;
using IV = stdx::rebind_simd_t<int, V>;

// truncate toward zero, then fix up negatives: no libm floor call
static inline V floor_fast(V x) {
    IV xi = stdx::static_simd_cast<IV>(x);
    V  t  = stdx::static_simd_cast<V>(xi);
    stdx::where(x < t, t) = t - V(1.0f);
    return t;
}

static inline V simd_exp(V x) {
    constexpr float log2e  = 1.44269504088896341f;
    constexpr float ln2_hi = 0.693145751953125f;      // hi/lo split keeps r exact
    constexpr float ln2_lo = 1.42860682030941723e-6f;

    x = stdx::max(x, V(-87.3f));                      // 2^n stays finite
    x = stdx::min(x, V(88.7f));

    V n = floor_fast(x * V(log2e) + V(0.5f));
    V r = x - n * V(ln2_hi) - n * V(ln2_lo);

    V p = V(0.0013842773f);                           // exp(r), |r| <= ln2/2
    p = p * r + V(0.0083312546f);
    p = p * r + V(0.0416664853f);
    p = p * r + V(0.1666666716f);
    p = p * r + V(0.5f);
    p = p * r + V(1.0f);
    p = p * r + V(1.0f);

    IV exp_bits = (stdx::static_simd_cast<IV>(n) + IV(127)) << 23;
    return p * __builtin_bit_cast(V, exp_bits);
}

volatile float sink = 0.0f;   // where the result goes; never read

int main(int argc, char**) {
    // argc rather than a literal: keeps the compiler from folding the kernel
    V y = simd_exp(V(float(argc)) + V([](int lane) { return 0.5f * float(lane); }));

#ifdef SIMD_MC_VERIFY
    float worst = 0.0f;
    for (int lane = 0; lane < int(V::size()); ++lane) {
        const float want = std::exp(1.0f + 0.5f * float(lane));
        worst = std::fmax(worst, std::fabs(y[lane] - want) / want);
    }
    std::printf("%d-wide exp(): worst relative error %.2e\n",
                int(V::size()), double(worst));
    return worst < 1e-6f ? 0 : 1;   // CI runs this: the kernel must stay accurate
#else
    sink = y[0];              // keep the result alive without printing anything
#endif
}
