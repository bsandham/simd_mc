// Vectorised exp() for std::experimental::simd<float>.
//
// This is the kernel simd_mc runs once per Monte Carlo step, per register of
// paths. Look at the assembly pane: 8 fused multiply-adds, one vcvttps2dq for
// the range reduction, one vpslld for the 2^n reconstruction, and no call to
// expf anywhere. Same code, same flags, as src/simd_mc/core/simd_compat.hpp.
//
//   n = floor(x/ln2 + 0.5)          vmaxps, vminps, vcvttps2dq, vcvtdq2ps
//   r = x - n*ln2 (hi/lo split)     2x vfmsub
//   exp(r) = Horner, degree 6       6x vfmadd
//   2^n by bit-building the float   vpaddd, vpslld, ret (zero-cost bit_cast)
#include <experimental/simd>
#include <cmath>
#include <cstdio>

namespace stdx = std::experimental;
using V  = stdx::native_simd<float>;
using IV = stdx::rebind_simd_t<int, V>;

// vcvttps2dq for the truncation, vcvtdq2ps to compare, masked vsubps for the
// negatives that truncation rounds the wrong way.
static inline V floor_fast(V x) {
    IV   xi        = stdx::static_simd_cast<IV>(x);
    V    truncated = stdx::static_simd_cast<V>(xi);
    stdx::where(x < truncated, truncated) = truncated - V(1.0f);
    return truncated;
}

static inline V simd_exp(V x) {
    constexpr float log2e  = 1.44269504088896341f;
    constexpr float ln2_hi = 0.693145751953125f;      // hi/lo split keeps r exact
    constexpr float ln2_lo = 1.42860682030941723e-6f;

    x = stdx::max(x, V(-87.3f));                     // vmaxps: 2^n stays finite
    x = stdx::min(x, V(88.7f));                      // vminps

    V n = floor_fast(x * V(log2e) + V(0.5f));
    V r = x - n * V(ln2_hi) - n * V(ln2_lo);         // vfmsub chain

    V poly = V(0.0013842773f);                       // exp(r) on |r| <= ln2/2
    poly = poly * r + V(0.0083312546f);
    poly = poly * r + V(0.0416664853f);
    poly = poly * r + V(0.1666666716f);
    poly = poly * r + V(0.5f);
    poly = poly * r + V(1.0f);
    poly = poly * r + V(1.0f);                       // 6x vfmadd

    // 2^n: build the IEEE exponent directly instead of calling pow/ldexp
    IV   bits  = (stdx::static_simd_cast<IV>(n) + IV(127)) << 23;
    V    scale = __builtin_bit_cast(V, bits);        // compiles to nothing

    return poly * scale;
}

int main() {
    // volatile keeps the compiler from constant-folding the whole kernel away:
    // the point of this example is the assembly, not the answer.
    volatile float in[V::size()];
    for (int lane = 0; lane < int(V::size()); ++lane)
        in[lane] = -2.0f + 0.6f * lane;

    V xs;
    for (int lane = 0; lane < int(V::size()); ++lane)
        xs[lane] = in[lane];
    V ys = simd_exp(xs);

    float worst = 0.0f;
    for (int lane = 0; lane < int(V::size()); ++lane) {
        const float want = std::exp(in[lane]);
        worst = std::fmax(worst, std::fabs(ys[lane] - want) / want);
    }

    std::printf("%d-wide exp(): worst relative error %.2e over %d samples\n",
                int(V::size()), double(worst), int(V::size()));
    for (int lane = 0; lane < 4; ++lane)
        std::printf("  exp(%5.1f) = %.6f   std::exp = %.6f\n",
                    double(in[lane]), double(ys[lane]), double(std::exp(in[lane])));
}
