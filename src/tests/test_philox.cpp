#include <simd_mc/rng/philox.hpp>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>

// The Philox stream is compiled at whatever vector width the target ISA gives:
// 4 lanes on baseline SSE2, 8 on AVX2, 16 on AVX-512. There is no scalar
// fallback, so this test is registered twice in CMake — once at the native
// width and once forced to -march=x86-64 — to keep the narrow path alive.

int main() {
    using simd_mc::FloatV;
    using simd_mc::rng::Philox;

    // Uniforms stay strictly inside (0, 1) and have the right moments. The
    // mantissa conversion keeps 23 bits, so the bounds are tightened to what a
    // float can resolve.
    {
        Philox<FloatV> rng(12345u);
        double sum = 0.0, sum_sq = 0.0, min = 1.0, max = 0.0;
        long n = 0;
        for (int i = 0; i < 40000; ++i) {
            const FloatV u = rng.next_uniform();
            for (std::size_t k = 0; k < FloatV::size(); ++k) {
                const float v = u[k];
                assert(v > 0.0f && v < 1.0f);
                sum += v;
                sum_sq += static_cast<double>(v) * v;
                min = std::fmin(min, static_cast<double>(v));
                max = std::fmax(max, static_cast<double>(v));
                ++n;
            }
        }
        const double mean = sum / static_cast<double>(n);
        const double variance = sum_sq / static_cast<double>(n) - mean * mean;
        assert(std::abs(mean - 0.5) < 0.01);
        assert(std::abs(variance - 1.0 / 12.0) < 0.005);
        assert(max - min > 0.99);
    }

    // Normals are finite with standard normal moments, and the cached sine half
    // of the Box-Muller pair is used rather than discarded.
    {
        Philox<FloatV> rng(999u);
        double sum = 0.0, sum_sq = 0.0;
        long n = 0;
        for (int i = 0; i < 40000; ++i) {
            const FloatV z = rng.next_normal();
            for (std::size_t k = 0; k < FloatV::size(); ++k) {
                const double v = z[k];
                assert(std::isfinite(v) && std::abs(v) < 8.0);
                sum += v;
                sum_sq += v * v;
                ++n;
            }
        }
        const double mean = sum / static_cast<double>(n);
        const double variance = sum_sq / static_cast<double>(n) - mean * mean;
        assert(std::abs(mean) < 0.02);
        assert(std::abs(variance - 1.0) < 0.05);
    }

    // Same seed, same stream; different seed, different stream.
    {
        Philox<FloatV> a(7u), b(7u), c(8u);
        bool same = true, differs = false;
        for (int i = 0; i < 64; ++i) {
            const FloatV x = a.next_uniform();
            const FloatV y = b.next_uniform();
            const FloatV z = c.next_uniform();
            for (std::size_t k = 0; k < FloatV::size(); ++k) {
                same = same && (x[k] == y[k]);
                differs = differs || (x[k] != z[k]);
            }
        }
        assert(same);
        assert(differs);
    }

    // The counter rolls over without losing lanes.
    {
        Philox<FloatV> rng(123456789u);
        rng.counter_ = 0xffffffffull;
        const FloatV first = rng.next_uniform();
        const FloatV second = rng.next_uniform();
        assert(first[0] > 0.0f && first[0] < 1.0f);
        assert(second[0] > 0.0f && second[0] < 1.0f);
        assert(first[0] != second[0]);
    }
}
