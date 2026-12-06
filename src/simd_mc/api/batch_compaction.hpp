#pragma once

#include "../compaction/strategies.hpp"

namespace simd_mc::batch_detail {
// Apply one survivor permutation to every piece of numeric path state.
template<class V, class IV>
inline void compact_state(typename V::mask_type live, V& spot, V& low,
                          V& high, IV& steps) {
#if defined(__AVX512F__)
    if constexpr (V::size() == 16) {
        const auto mask = __builtin_bit_cast(__mmask16, live);
        spot = __builtin_bit_cast(V, _mm512_maskz_compress_ps(mask, __builtin_bit_cast(__m512, spot)));
        low = __builtin_bit_cast(V, _mm512_maskz_compress_ps(mask, __builtin_bit_cast(__m512, low)));
        high = __builtin_bit_cast(V, _mm512_maskz_compress_ps(mask, __builtin_bit_cast(__m512, high)));
        steps = __builtin_bit_cast(IV, _mm512_maskz_compress_epi32(mask, __builtin_bit_cast(__m512i, steps)));
        return;
    }
#endif
#if defined(__AVX2__)
    if constexpr (V::size() == 8) {
        const unsigned bits = _mm256_movemask_ps(__builtin_bit_cast(__m256, live));
        const auto indices = _mm256_load_si256(reinterpret_cast<const __m256i*>(compaction::detail::permutation(bits).lane.data()));
        spot = __builtin_bit_cast(V, _mm256_permutevar8x32_ps(__builtin_bit_cast(__m256, spot), indices));
        low = __builtin_bit_cast(V, _mm256_permutevar8x32_ps(__builtin_bit_cast(__m256, low), indices));
        high = __builtin_bit_cast(V, _mm256_permutevar8x32_ps(__builtin_bit_cast(__m256, high), indices));
        steps = __builtin_bit_cast(IV, _mm256_permutevar8x32_epi32(__builtin_bit_cast(__m256i, steps), indices));
        return;
    }
#endif
#if defined(__SSE2__)
    if constexpr (V::size() == 4) {
        const unsigned bits = _mm_movemask_ps(__builtin_bit_cast(__m128, live));
        spot = __builtin_bit_cast(V, compaction::detail::compact_shuffle_sse2(__builtin_bit_cast(__m128, spot), bits));
        low = __builtin_bit_cast(V, compaction::detail::compact_shuffle_sse2(__builtin_bit_cast(__m128, low), bits));
        high = __builtin_bit_cast(V, compaction::detail::compact_shuffle_sse2(__builtin_bit_cast(__m128, high), bits));
        steps = __builtin_bit_cast(IV, compaction::detail::compact_shuffle_sse2(__builtin_bit_cast(__m128, steps), bits));
    }
#endif
}
}
