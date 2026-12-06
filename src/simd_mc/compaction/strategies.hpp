#pragma once
/// simd_mc/compaction/strategies.hpp
/// EveryStep and Adaptive compaction strategies.
///
/// on avx-512 uses VCOMPRESSPS / VPCOMPRESSD for hot registers. else portable scalar shuffle.

#include "../core/lane_register.hpp"
#include "../core/simd_compat.hpp"
#include <bit>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace simd_mc::compaction {

namespace detail {

#ifdef __SSE2__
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
    // The portable four-lane implementation always clears vacated lanes.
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
struct alignas(32) Permutation { std::array<int32_t, 8> lane{}; };

consteval auto make_permutations() {
    std::array<Permutation, 256> table{};
    for (unsigned bits = 0; bits < 256; ++bits) {
        unsigned out = 0;
        for (unsigned in = 0; in < 8; ++in)
            if (bits & (1u << in)) table[bits].lane[out++] = static_cast<int32_t>(in);
    }
    return table;
}

constexpr const Permutation& permutation(unsigned bits) {
    static constexpr auto table = make_permutations();
    return table[bits];
}

template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_avx2(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                        bool clear_tail = true) {
    const unsigned bits = static_cast<unsigned>(_mm256_movemask_ps(
        __builtin_bit_cast(__m256, !lanes.needs_refill)));
    const unsigned count = std::popcount(bits);
    const auto indexes = _mm256_load_si256(reinterpret_cast<const __m256i*>(
        permutation(bits).lane.data()));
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

template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_portable(LaneRegister<V, TrackMetadata, TrackWeight>& lanes) {
    using T = typename V::value_type;
    constexpr std::size_t W = V::size();

    std::array<T,        W> new_spot{};
    std::array<T,        W> new_weight{};
    std::array<int32_t,  W> new_steps{};
    std::array<LaneRole, W> new_role{};
    std::array<uint64_t, W> new_path_id{};

    std::size_t write = 0;
    for (std::size_t read = 0; read < W; ++read) {
        if (!lanes.needs_refill[read]) {
            new_spot[write]    = static_cast<T>(lanes.spot[read]);
            if constexpr (TrackWeight)
                new_weight[write] = static_cast<T>(lanes.survival_weight[read]);
            new_steps[write]   = static_cast<int32_t>(lanes.steps_remaining[read]);
            new_role[write]    = (lanes.role[read] == LaneRole::HasPartner)
                                    ? LaneRole::Independent
                                    : lanes.role[read];
            if constexpr (TrackMetadata) new_path_id[write] = lanes.path_id[read];
            ++write;
        }
    }

    std::size_t n_live = write;
    for (std::size_t i = n_live; i < W; ++i) {
        new_spot[i] = T(0); new_steps[i] = 0;
        if constexpr (TrackWeight) new_weight[i] = T(1);
        new_role[i] = LaneRole::Dead;
    }

    for (std::size_t i = 0; i < W; ++i) {
        lanes.spot[i] = new_spot[i];
        if constexpr (TrackWeight) lanes.survival_weight[i] = new_weight[i];
        lanes.steps_remaining[i] = new_steps[i]; lanes.role[i] = new_role[i];
        if constexpr (TrackMetadata) {
            lanes.path_id[i] = new_path_id[i];
            lanes.partner_lane[i] = -1;
        }
    }

    for (std::size_t i = 0; i < W; ++i) {
        lanes.needs_refill[i] = (i >= n_live);
        lanes.alive[i]        = (i < n_live);
    }
}

#ifdef __AVX512F__
/// avx-512 hardware compaction for 16wide vectors
/// VCOMPRESSPS for spot/weight, VPCOMPRESSD for steps_remaining
template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes_avx512(LaneRegister<V, TrackMetadata, TrackWeight>& lanes) {
    constexpr std::size_t W = V::size();

    uint16_t live_bits = 0;
    for (std::size_t i = 0; i < W; ++i)
        if (!lanes.needs_refill[i]) live_bits |= (1u << i);

    __mmask16 live_mask = _cvtu32_mask16(live_bits);
    int n_live = __builtin_popcount(live_bits);

    // VCOMPRESSPS: spot
    __m512 spot_raw = __builtin_bit_cast(__m512, lanes.spot);
    alignas(64) float spot_buf[16];
    _mm512_mask_compressstoreu_ps(spot_buf, live_mask, spot_raw);
    for (int i = n_live; i < 16; ++i) spot_buf[i] = 0.0f;
    lanes.spot = __builtin_bit_cast(V, _mm512_load_ps(spot_buf));

    // VCOMPRESSPS: survival_weight
    if constexpr (TrackWeight) {
        __m512 wt_raw = __builtin_bit_cast(__m512, lanes.survival_weight);
        alignas(64) float wt_buf[16];
        _mm512_mask_compressstoreu_ps(wt_buf, live_mask, wt_raw);
        for (int i = n_live; i < 16; ++i) wt_buf[i] = 1.0f;
        lanes.survival_weight = __builtin_bit_cast(V, _mm512_load_ps(wt_buf));
    }

    // VPCOMPRESSD: steps_remaining
    __m512i steps_raw = __builtin_bit_cast(__m512i, lanes.steps_remaining);
    alignas(64) int32_t steps_buf[16];
    _mm512_mask_compressstoreu_epi32(steps_buf, live_mask, steps_raw);
    for (int i = n_live; i < 16; ++i) steps_buf[i] = 0;
    lanes.steps_remaining = __builtin_bit_cast(decltype(lanes.steps_remaining), _mm512_load_epi32(steps_buf));

    // scalar shuffle
    std::array<LaneRole, W> new_role{};
    std::array<uint64_t, W> new_path_id{};

    std::size_t write = 0;
    for (std::size_t read = 0; read < W; ++read) {
        if (live_bits & (1u << read)) {
            new_role[write]    = (lanes.role[read] == LaneRole::HasPartner)
                                    ? LaneRole::Independent
                                    : lanes.role[read];
            if constexpr (TrackMetadata) new_path_id[write] = lanes.path_id[read];
            ++write;
        }
    }
    for (std::size_t i = n_live; i < W; ++i) {
        new_role[i] = LaneRole::Dead;
    }
    lanes.role         = new_role;
    if constexpr (TrackMetadata) {
        lanes.path_id = new_path_id;
        lanes.partner_lane.fill(-1);
    }

    for (std::size_t i = 0; i < W; ++i) {
        lanes.needs_refill[i] = (static_cast<int>(i) >= n_live);
        lanes.alive[i]        = (static_cast<int>(i) < n_live);
    }
}
#endif

/// dispatch: avx-512 hardware path when available and width matches
template <typename V, bool TrackMetadata, bool TrackWeight>
void compact_lanes(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                   bool clear_tail = true) {
#ifdef __AVX512F__
    if constexpr (V::size() == 16) {
        compact_lanes_avx512(lanes);
#ifdef __AVX2__
    } else if constexpr (V::size() == 8) {
        compact_lanes_avx2(lanes, clear_tail);
#endif
    } else {
        compact_lanes_portable(lanes);
    }
#elif defined(__AVX2__)
    if constexpr (V::size() == 8) compact_lanes_avx2(lanes, clear_tail);
    else compact_lanes_portable(lanes);
#else
#if defined(__SSE2__)
    if constexpr (V::size() == 4) compact_lanes_sse2(lanes);
    else compact_lanes_portable(lanes);
#else
    compact_lanes_portable(lanes);
#endif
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
