#include <simd_mc/core/simd_compat.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstddef>

// Direct numerics for the vectorised kernels in core/simd_compat.hpp.
// GBM::evolve() and the Brownian-bridge barrier depend on these, but until
// now they were only exercised indirectly through pricing tests. Each lane
// gets a distinct input so a lane-crossing bug cannot hide behind a
// broadcast value. Reference values come from libm in double precision.
int main() {
    using simd_mc::FloatV;
    using simd_mc::simd_exp;
    using simd_mc::simd_log;
    using simd_mc::simd_sincos;
    constexpr std::size_t W = FloatV::size();

    // simd_exp vs std::exp over [-87, 88]: measured max relative error is
    // ~4.4e-7 (a few float ulps), so 2e-6 leaves headroom without going soft.
    {
        double max_rel = 0.0;
        for (int i = 0; i <= 20000; ++i) {
            FloatV x;
            for (std::size_t k = 0; k < W; ++k)
                x[k] = -87.0f + 175.0f * static_cast<float>(i * W + k) /
                                     static_cast<float>(20000 * W);
            const FloatV y = simd_exp(x);
            for (std::size_t k = 0; k < W; ++k) {
                const double ref = std::exp(static_cast<double>(x[k]));
                const double rel = std::abs(y[k] - ref) / ref;
                if (rel > max_rel) max_rel = rel;
            }
        }
        assert(max_rel < 2e-6);
    }

    // Clamp behaviour: inputs are clamped to [-87.3, 88.7] before the
    // polynomial, so anything beyond must give exactly the boundary value.
    {
        const FloatV hi = simd_exp(FloatV(100.0f));
        const FloatV hi_edge = simd_exp(FloatV(88.7f));
        const FloatV lo = simd_exp(FloatV(-100.0f));
        const FloatV lo_edge = simd_exp(FloatV(-87.3f));
        for (std::size_t k = 0; k < W; ++k) {
            assert(hi[k] == hi_edge[k]);
            assert(lo[k] == lo_edge[k]);
            assert(lo[k] > 0.0f);
        }
        // Just inside the clamp the result is still finite.
        const FloatV near_hi = simd_exp(FloatV(88.0f));
        for (std::size_t k = 0; k < W; ++k)
            assert(std::isfinite(near_hi[k]));
    }

    // simd_log vs std::log over (0, 1e6], sampled log-uniformly down to
    // e^-20 so the small-argument end is covered too. Measured max
    // absolute error is ~3e-6.
    {
        double max_abs = 0.0;
        const double top = std::log(1e6);
        for (int i = 0; i <= 20000; ++i) {
            FloatV x;
            for (std::size_t k = 0; k < W; ++k) {
                const double t = -20.0 + (top + 20.0) *
                    static_cast<double>(i * W + k) /
                    static_cast<double>(20000 * W);
                x[k] = static_cast<float>(std::exp(t));
            }
            const FloatV y = simd_log(x);
            for (std::size_t k = 0; k < W; ++k) {
                const double ref = std::log(static_cast<double>(x[k]));
                const double err = std::abs(y[k] - ref);
                if (err > max_abs) max_abs = err;
            }
        }
        assert(max_abs < 1e-5);
        // Exact anchor: log(1) == 0.
        const FloatV one = simd_log(FloatV(1.0f));
        for (std::size_t k = 0; k < W; ++k) assert(one[k] == 0.0f);
    }

    // simd_sincos vs std::sin/std::cos over its documented range [0, 2pi).
    // The reduced-range polynomials are low degree, so the measured max
    // absolute error is ~9e-4; 2e-3 pins that without pretending to ulps.
    {
        double max_sin = 0.0, max_cos = 0.0;
        const double two_pi = 6.283185307179586;
        for (int i = 0; i <= 20000; ++i) {
            FloatV x;
            for (std::size_t k = 0; k < W; ++k)
                x[k] = static_cast<float>(
                    two_pi * static_cast<double>(i * W + k) /
                    static_cast<double>(20001 * W));
            const auto sc = simd_sincos(x);
            for (std::size_t k = 0; k < W; ++k) {
                const double s_err =
                    std::abs(sc.sin_val[k] - std::sin(static_cast<double>(x[k])));
                const double c_err =
                    std::abs(sc.cos_val[k] - std::cos(static_cast<double>(x[k])));
                if (s_err > max_sin) max_sin = s_err;
                if (c_err > max_cos) max_cos = c_err;
            }
        }
        assert(max_sin < 2e-3);
        assert(max_cos < 2e-3);
    }

    return 0;
}
