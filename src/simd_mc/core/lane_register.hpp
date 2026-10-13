#pragma once
/// simd_mc/core/lane_register.hpp

#include "simd_compat.hpp"
#include <array>
#include <cstdint>

namespace simd_mc {

enum class LaneRole : uint8_t {
    Independent,
    HasPartner,
    Antithetic,
    Completed,
    Dead
};

template <std::size_t Width, bool TrackMetadata>
struct LaneMetadata {};

template <std::size_t Width>
struct LaneMetadata<Width, true> {
    std::array<uint64_t, Width> path_id{};
    std::array<int, Width> partner_lane{};

    void clear_metadata() {
        path_id.fill(0);
        partner_lane.fill(-1);
    }
};

template <typename V, bool TrackWeight>
struct LaneWeight {};

template <typename V>
struct LaneWeight<V, true> {
    V survival_weight;
    void clear_weight() { survival_weight = V(typename V::value_type(1)); }
};

/// The public form retains path metadata for custom policies. Built-in
/// pricing uses the lean form because neither field affects its payoffs.
template <typename V, bool TrackMetadata = true, bool TrackWeight = true>
struct LaneRegister : LaneMetadata<V::size(), TrackMetadata>, LaneWeight<V, TrackWeight> {
    using value_type = typename V::value_type;
    using mask_type  = typename V::mask_type;
    static constexpr std::size_t width = V::size();
    static constexpr bool track_metadata = TrackMetadata;
    static constexpr bool track_weight = TrackWeight;

    // hot
    V         spot;
    IntV      steps_remaining;           // vpaddd for decrement, vpcmpeqd for done check

    // warm
    std::array<LaneRole, width> role{};

    mask_type alive;
    mask_type needs_refill;

    void clear() {
        spot = V(value_type(0));
        if constexpr (TrackWeight) this->clear_weight();
        steps_remaining = IntV(0);
        alive = mask_type(true);
        needs_refill = mask_type(false);
        role.fill(LaneRole::Independent);
        if constexpr (TrackMetadata) this->clear_metadata();
    }
};

} // namespace simd_mc
