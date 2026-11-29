#pragma once
/// simd_mc/rng/philox.hpp
/// vectorised Philox-2x32-10 RNG with cached Box-Muller
///
/// wlanes are hashed in parallel using stdx::simd<uint32_t>
/// Philox Feistel rounds compile to vpmuludq + vpxord + vpaddd

#include "../core/simd_compat.hpp"
#include <cstdint>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace simd_mc::rng {

using U32V = stdx::rebind_simd_t<uint32_t, FloatV>;

namespace detail {

/// vectorised widening multiply: a[i] * b > (hi[i], lo[i]) for all lanes
/// compiles to vpmuludq + vpsrlq + vpshufd (handles evn/odd lanes)
template <typename UIntV>
inline void mulhilo(UIntV a, uint32_t b, UIntV& out_hi, UIntV& out_lo) {
#ifdef __AVX2__
    if constexpr (UIntV::size() == 8) {
        const auto av = __builtin_bit_cast(__m256i, a);
        const auto bv = _mm256_set1_epi32(static_cast<int32_t>(b));
        const auto even = _mm256_mul_epu32(av, bv);
        const auto odd = _mm256_mul_epu32(_mm256_srli_epi64(av, 32), bv);
        out_hi = __builtin_bit_cast(UIntV,
            _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xaa));
        out_lo = __builtin_bit_cast(UIntV,
            _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xaa));
        return;
    }
#endif
    for (std::size_t i = 0; i < UIntV::size(); ++i) {
        uint64_t product = uint64_t(uint32_t(a[i])) * b;
        out_hi[i] = uint32_t(product >> 32);
        out_lo[i] = uint32_t(product);
    }
}

/// vectorised Philox-2x32-10: hash all W counters in parallel
///
/// 10 Feistel rounds of: multiply, XOR with key, advance key
/// gcc compiles to - (vpmuludq + vpsrlq + vpshufd + vpxord + vpaddd)
inline U32V philox_hash_vec(U32V lo, U32V hi, U32V key) {
    constexpr uint32_t PHILOX_M = 0xD2511F53u;
    constexpr uint32_t PHILOX_W = 0x9E3779B9u;

    for (int round = 0; round < 10; ++round) {
        U32V new_hi, new_lo;
        mulhilo(lo, PHILOX_M, new_hi, new_lo);
        lo = new_hi ^ hi ^ key;
        hi = new_lo;
        key = key + U32V(PHILOX_W);
    }
    return lo;
}

/// vectorised uint32 >  float in (0, 1).
/// compiles to: vpord + vcvtdq2ps + vmulps
inline FloatV u32_to_float01_vec(U32V x) {
    x = x | U32V(1u);
    // need unsigned >  float, but stdx::static_simd_cast treats as signed
    // use standard (x | 1) * (1/2^32) approach via per-element conversion since stdx doesn't provide unsigned > float directly
    FloatV result;
    for (std::size_t i = 0; i < FloatV::size(); ++i)
        result[i] = float(uint32_t(x[i])) * (1.0f / 4294967296.0f);
    return result;
}

} // namespace detail

template <typename V>
struct Philox {
    using value_type = typename V::value_type;
    static constexpr std::size_t W = V::size();

    uint32_t seed_    = 42;
    uint64_t counter_ = 0;

    V      cached_normal_{value_type(0)};
    bool   has_cached_ = false;

    explicit Philox(uint32_t seed = 42) : seed_(seed) {}

    /// constructs W counters (base + lane offset), hashes all W in parallel via vectorised Philox, converts to float
    /// one scalar loop in u32> float conversion (stdx lacks unsigned > float cast; this is one concession we make)
    [[nodiscard]] V next_uniform() {
        U32V offsets([](auto i) { return uint32_t(i); });
        U32V base{uint32_t(counter_)};
        U32V lo = base + offsets;
        U32V hi{uint32_t(counter_ >> 32)};
        stdx::where(lo < base, hi) = hi + U32V(1u);
        counter_ += W;

        U32V hashed = detail::philox_hash_vec(lo, hi, U32V(seed_));
        return detail::u32_to_float01_vec(hashed);
    }


    [[nodiscard]] V next_normal() {
        if (has_cached_) {
            has_cached_ = false;
            return cached_normal_;
        }

        V u1 = next_uniform();
        V u2 = next_uniform();

        constexpr float two_pi = 6.2831853071795864f;
        V radius = simd_sqrt(V(-2.0f) * simd_log(u1));   // vsqrtps(vmulps(simd_log))
        V angle  = V(two_pi) * u2;                         // vmulps

        auto [sin_val, cos_val] = simd_sincos(angle);      // scalar fallback (cached)

        cached_normal_ = radius * sin_val;
        has_cached_ = true;

        return radius * cos_val;
    }
};

} // namespace simd_mc::rng
