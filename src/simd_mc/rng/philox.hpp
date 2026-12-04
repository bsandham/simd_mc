#pragma once
/// simd_mc/rng/philox.hpp
/// vectorised Philox-2x32-10 RNG with cached Box-Muller
///
/// wlanes are hashed in parallel using stdx::simd<uint32_t>
/// Philox Feistel rounds compile to vpmuludq + vpxord + vpaddd

#include "../core/simd_compat.hpp"
#include <cstdint>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace simd_mc::rng {

using U32V = stdx::rebind_simd_t<uint32_t, FloatV>;

namespace detail {

/// vectorised widening multiply: a[i] * b > (hi[i], lo[i]) for all lanes
///
/// Every supported vector width has a real SIMD implementation; there is no
/// scalar per-lane fallback. A width without one fails to compile instead of
/// silently running eight times slower, which is exactly the failure mode this
/// library exists to argue against.
///   AVX-512 (16 lanes): vpmuludq + vpsrlq + mask blend
///   AVX2    ( 8 lanes): vpmuludq + vpsrlq + vpblendd
///   SSE2    ( 4 lanes): vpmuludq + vpsrlq + vpblendd
template <typename UIntV>
inline void mulhilo(UIntV a, uint32_t b, UIntV& out_hi, UIntV& out_lo) {
    // Only the even 32-bit elements are multiplied, so the odd lanes are shifted
    // into place and blended back.
    if constexpr (UIntV::size() == 16) {
#if defined(__AVX512F__)
        const auto av = __builtin_bit_cast(__m512i, a);
        const auto bv = _mm512_set1_epi32(static_cast<int32_t>(b));
        const auto even = _mm512_mul_epu32(av, bv);
        const auto odd = _mm512_mul_epu32(_mm512_srli_epi64(av, 32), bv);
        out_hi = __builtin_bit_cast(UIntV,
            _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd));
        out_lo = __builtin_bit_cast(UIntV,
            _mm512_mask_blend_epi32(0xAAAA, even, _mm512_slli_epi64(odd, 32)));
#else
        static_assert(UIntV::size() == 0, "16-lane Philox requires AVX-512F");
#endif
    } else if constexpr (UIntV::size() == 8) {
#if defined(__AVX2__)
        const auto av = __builtin_bit_cast(__m256i, a);
        const auto bv = _mm256_set1_epi32(static_cast<int32_t>(b));
        const auto even = _mm256_mul_epu32(av, bv);
        const auto odd = _mm256_mul_epu32(_mm256_srli_epi64(av, 32), bv);
        out_hi = __builtin_bit_cast(UIntV,
            _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xaa));
        out_lo = __builtin_bit_cast(UIntV,
            _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xaa));
#else
        static_assert(UIntV::size() == 0, "8-lane Philox requires AVX2");
#endif
    } else if constexpr (UIntV::size() == 4) {
#if defined(__SSE2__)
        // SSE2 has no variable blend, so interleave the halves with 2 unpacks
        // and 2 lane shuffles instead of a mask blend.
        const auto av = __builtin_bit_cast(__m128i, a);
        const auto bv = _mm_set1_epi32(static_cast<int32_t>(b));
        const auto even = _mm_mul_epu32(av, bv);
        const auto odd = _mm_mul_epu32(_mm_srli_epi64(av, 32), bv);
        const auto lo_pair = _mm_unpacklo_epi32(even, odd);   // e0_lo o0_lo e0_hi o0_hi
        const auto hi_pair = _mm_unpackhi_epi32(even, odd);   // e1_lo o1_lo e1_hi o1_hi
        out_lo = __builtin_bit_cast(UIntV, _mm_shuffle_ps(
            __builtin_bit_cast(__m128, lo_pair),
            __builtin_bit_cast(__m128, hi_pair), _MM_SHUFFLE(1, 0, 1, 0)));
        out_hi = __builtin_bit_cast(UIntV, _mm_shuffle_ps(
            __builtin_bit_cast(__m128, lo_pair),
            __builtin_bit_cast(__m128, hi_pair), _MM_SHUFFLE(3, 2, 3, 2)));
#else
        static_assert(UIntV::size() == 0, "4-lane Philox requires SSE2");
#endif
    } else {
        static_assert(UIntV::size() == 0,
                      "no vectorised 32x32->64 multiply for this vector width");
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
///
/// The mantissa trick avoids depending on how a signed integer to float cast is
/// implemented: keep the high 23 bits, OR them into the mantissa of 1.0f, read
/// the result back as a float in [1, 2), and subtract one. The forced low bit
/// keeps the result strictly positive, so Box-Muller's log() never sees zero.
/// Four vector ops, no lane extraction.
///   vpsrld + vpord + vpord + vsubps
inline FloatV u32_to_float01_vec(U32V x) {
    const U32V mantissa = ((x >> U32V(9)) | U32V(1u)) | U32V(0x3F800000u);
    return __builtin_bit_cast(FloatV, mantissa) - FloatV(1.0f);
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
