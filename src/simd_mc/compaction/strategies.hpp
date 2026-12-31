#pragma once
/// simd_mc/compaction/strategies.hpp
/// EveryStep and Adaptive compaction strategies.

#include "../core/lane_register.hpp"
#include "../core/simd_compat.hpp"
#include <bit>

#include <immintrin.h>
#include <type_traits>

namespace simd_mc::compaction {

namespace detail {

#if !defined(__AVX2__)
// SSE2 shuffle immediates are selected from the sixteen live-lane masks.
inline __m128 compact_shuffle_sse2(__m128 value, unsigned bits) {
    switch (bits) {
    case 0: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 0, 0));
    case 1: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 0, 0));
    case 2: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 0, 1));
    case 3: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 1, 0));
    case 4: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 0, 2));
    case 5: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 2, 0));
    case 6: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 2, 1));
    case 7: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 2, 1, 0));
    case 8: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 0, 3));
    case 9: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 3, 0));
    case 10: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 3, 1));
    case 11: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 3, 1, 0));
    case 12: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 0, 3, 2));
    case 13: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 3, 2, 0));
    case 14: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(0, 3, 2, 1));
    case 15: return _mm_shuffle_ps(value, value, _MM_SHUFFLE(3, 2, 1, 0));
    }
    return value;
}

template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_sse2(LaneRegister<V, TrackMetadata, TrackWeight>& lanes) {
    const unsigned bits = static_cast<unsigned>(_mm_movemask_ps(
        __builtin_bit_cast(__m128, !lanes.needs_refill)));
    const unsigned count = std::popcount(bits);
    lanes.spot = __builtin_bit_cast(V, compact_shuffle_sse2(__builtin_bit_cast(__m128, lanes.spot), bits));
    if constexpr (TrackWeight)
        lanes.survival_weight = __builtin_bit_cast(V, compact_shuffle_sse2(__builtin_bit_cast(__m128, lanes.survival_weight), bits));
    lanes.steps_remaining = __builtin_bit_cast(decltype(lanes.steps_remaining),
        compact_shuffle_sse2(__builtin_bit_cast(__m128, lanes.steps_remaining), bits));
    V positions([](auto i) { return float(i); });
    lanes.alive = positions < V(float(count));
    lanes.needs_refill = !lanes.alive;
    // The four-lane implementation always clears vacated lanes.
    stdx::where(lanes.needs_refill, lanes.spot) = V(0.0f);
    if constexpr (TrackWeight) stdx::where(lanes.needs_refill, lanes.survival_weight) = V(1.0f);
    stdx::where(float_mask_to_int(lanes.needs_refill), lanes.steps_remaining) = IntV(0);
    std::array<LaneRole, 4> roles{};
    std::array<uint64_t, 4> ids{};
    unsigned write = 0;
    for (unsigned read = 0; read < 4; ++read) {
        if (bits & (1u << read)) {
            roles[write] = lanes.role[read] == LaneRole::HasPartner ? LaneRole::Independent : lanes.role[read];
            if constexpr (TrackMetadata) ids[write] = lanes.path_id[read];
            ++write;
        }
    }
    for (unsigned i = count; i < 4; ++i) roles[i] = LaneRole::Dead;
    lanes.role = roles;
    if constexpr (TrackMetadata) {
        lanes.path_id = ids;
        lanes.partner_lane.fill(-1);
    }
}
#endif

#ifdef __AVX2__
// A lane index fits in one byte. Expand the selected eight bytes in a
// single vpmovzxbd load, keeping the 256-mask table at 2 KiB.
inline __m256i permutation(unsigned bits) {
    alignas(64) static constexpr auto table = [] {
        std::array<std::array<uint8_t, 8>, 256> rows{};
        for (unsigned mask = 0; mask < rows.size(); ++mask) {
            unsigned out = 0;
            for (uint8_t in = 0; in < 8; ++in)
                if (mask & (1u << in)) rows[mask][out++] = in;
        }
        return rows;
    }();
    return _mm256_cvtepu8_epi32(_mm_loadu_si64(table[bits].data()));
}

template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_avx2(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                        bool clear_tail = true) {
    const unsigned bits = static_cast<unsigned>(_mm256_movemask_ps(
        __builtin_bit_cast(__m256, !lanes.needs_refill)));
    const unsigned count = std::popcount(bits);
    const auto indexes = permutation(bits);
    lanes.spot = __builtin_bit_cast(V, _mm256_permutevar8x32_ps(
        __builtin_bit_cast(__m256, lanes.spot), indexes));
    if constexpr (TrackWeight)
        lanes.survival_weight = __builtin_bit_cast(V, _mm256_permutevar8x32_ps(
            __builtin_bit_cast(__m256, lanes.survival_weight), indexes));
    lanes.steps_remaining = __builtin_bit_cast(decltype(lanes.steps_remaining), _mm256_permutevar8x32_epi32(
        __builtin_bit_cast(__m256i, lanes.steps_remaining), indexes));

    V positions([](auto i) { return float(i); });
    lanes.alive = positions < V(float(count));
    lanes.needs_refill = !lanes.alive;
    if (clear_tail) {
        stdx::where(lanes.needs_refill, lanes.spot) = V(0.0f);
        if constexpr (TrackWeight)
            stdx::where(lanes.needs_refill, lanes.survival_weight) = V(1.0f);
        stdx::where(float_mask_to_int(lanes.needs_refill), lanes.steps_remaining) = IntV(0);
    }

    std::array<LaneRole, 8> roles{};
    unsigned write = 0;
    for (unsigned read = 0; read < 8; ++read) {
        if (bits & (1u << read)) {
            roles[write] = lanes.role[read] == LaneRole::HasPartner
                ? LaneRole::Independent : lanes.role[read];
            ++write;
        }
    }
    for (unsigned i = count; i < 8; ++i) roles[i] = LaneRole::Dead;
    lanes.role = roles;
    if constexpr (TrackMetadata) {
        std::array<uint64_t, 8> ids{};
        unsigned out = 0;
        for (unsigned in = 0; in < 8; ++in)
            if (bits & (1u << in)) ids[out++] = lanes.path_id[in];
        lanes.path_id = ids;
        lanes.partner_lane.fill(-1);
    }
}
#endif

#ifdef __AVX512F__
/// AVX-512 hardware compaction for 16-wide vectors, entirely in registers:
/// the live mask converts directly to a k-register and VCOMPRESSPS /
/// VPCOMPRESSD pack spot, survival weight and steps_remaining with no
/// stack buffers. Inactive tails are blended back to their cleared
/// values (spot 0, weight 1, steps 0), matching the SSE2/AVX2 paths.
template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_avx512(LaneRegister<V, TrackMetadata, TrackWeight>& lanes) {
    constexpr std::size_t W = V::size();
    static_assert(W == 16, "AVX-512 lane compaction is 16-lane only");

    const __mmask16 live_mask =
        __builtin_bit_cast(__mmask16, !lanes.needs_refill);
    const unsigned live_bits = static_cast<unsigned>(live_mask);
    const int n_live = std::popcount(live_bits);
    // Lanes at or beyond n_live are the inactive tail.
    const __mmask16 tail_mask = static_cast<__mmask16>(0xffffu << n_live);

    lanes.spot = __builtin_bit_cast(V, _mm512_mask_blend_ps(tail_mask,
        _mm512_maskz_compress_ps(live_mask, __builtin_bit_cast(__m512, lanes.spot)),
        _mm512_setzero_ps()));
    if constexpr (TrackWeight)
        lanes.survival_weight = __builtin_bit_cast(V, _mm512_mask_blend_ps(tail_mask,
            _mm512_maskz_compress_ps(live_mask,
                __builtin_bit_cast(__m512, lanes.survival_weight)),
            _mm512_set1_ps(1.0f)));
    lanes.steps_remaining = __builtin_bit_cast(decltype(lanes.steps_remaining),
        _mm512_mask_blend_epi32(tail_mask,
            _mm512_maskz_compress_epi32(live_mask,
                __builtin_bit_cast(__m512i, lanes.steps_remaining)),
            _mm512_setzero_si512()));

    V positions([](auto i) { return float(i); });
    lanes.alive = positions < V(float(n_live));
    lanes.needs_refill = !lanes.alive;

    // Roles and optional metadata are per-lane bookkeeping, not numeric
    // state; they follow the same stable survivor order.
    std::array<LaneRole, W> new_role{};
    std::array<uint64_t, W> new_path_id{};
    std::size_t write = 0;
    for (std::size_t read = 0; read < W; ++read) {
        if (live_bits & (1u << read)) {
            new_role[write] = lanes.role[read] == LaneRole::HasPartner
                ? LaneRole::Independent : lanes.role[read];
            if constexpr (TrackMetadata) new_path_id[write] = lanes.path_id[read];
            ++write;
        }
    }
    for (std::size_t i = static_cast<std::size_t>(n_live); i < W; ++i)
        new_role[i] = LaneRole::Dead;
    lanes.role = new_role;
    if constexpr (TrackMetadata) {
        lanes.path_id = new_path_id;
        lanes.partner_lane.fill(-1);
    }
}
#endif

template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                   [[maybe_unused]] bool clear_tail = true) {
    static_assert(std::is_same_v<V, FloatV>, "compaction requires native float lanes");
#if defined(__AVX512F__)
    compact_lanes_avx512(lanes);
#elif defined(__AVX2__)
    compact_lanes_avx2(lanes, clear_tail);
#else
    compact_lanes_sse2(lanes);
#endif
}

} // namespace detail

struct EveryStep {
    template <typename V, bool TrackMetadata, bool TrackWeight>
    bool maybe_compact(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                       bool clear_tail = true) {
        if (none_of(lanes.needs_refill)) return false;
        detail::compact_lanes(lanes, clear_tail);
        return true;
    }
};

struct Adaptive {
    int threshold = 4;

    template <typename V, bool TrackMetadata, bool TrackWeight>
    bool maybe_compact(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                       bool clear_tail = true) {
        int dead_count = popcount(lanes.needs_refill);
        if (dead_count < threshold && dead_count < static_cast<int>(V::size())) return false;
        detail::compact_lanes(lanes, clear_tail);
        return true;
    }
};

} // namespace simd_mc::compaction
