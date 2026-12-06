#pragma once
/// simd_mc/refill/policies.hpp

#include "../core/lane_register.hpp"
#include <cstdint>

namespace simd_mc::refill {

struct Independent {
    float    initial_spot = 100.0f;
    int      total_steps  = 252;
    uint64_t next_path_id = 0;

    template <typename V, bool TrackMetadata, bool TrackWeight>
    void fill(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
              typename V::mask_type vacated) {
        stdx::where(vacated, lanes.spot) = V(initial_spot);
        stdx::where(float_mask_to_int(vacated), lanes.steps_remaining) = IntV(total_steps);
        if constexpr (TrackWeight) stdx::where(vacated, lanes.survival_weight) = V(1.0f);
        for (std::size_t i = 0; i < V::size(); ++i) {
            if (!vacated[i]) continue;
            lanes.role[i]            = LaneRole::Independent;
            if constexpr (TrackMetadata) {
                lanes.path_id[i] = next_path_id++;
                lanes.partner_lane[i] = -1;
            }
        }
    }
};

struct AntitheticPreferred {
    float    initial_spot = 100.0f;
    int      total_steps  = 252;
    uint64_t next_path_id = 0;

    template <typename V, bool TrackMetadata, bool TrackWeight>
    void fill(LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
              typename V::mask_type vacated) {
        for (std::size_t i = 0; i < V::size(); ++i) {
            if (!vacated[i]) continue;

            int partner = find_available_partner(lanes, i);

            if (partner >= 0) {
                // antithetic starts at S₀ with full path length, this gives partial anticorrelation (only for the overlapping future steps), but doesn't introduce barrier bias
                // phase correction (cloning partner's spot) is biased for barrier options because it skips early barrier checks
                lanes.spot[i]            = initial_spot;
                lanes.steps_remaining[i] = total_steps;
                lanes.role[i]            = LaneRole::Antithetic;
                if constexpr (TrackWeight) lanes.survival_weight[i] = 1.0f;
                if constexpr (TrackMetadata) {
                    lanes.path_id[i] = next_path_id++;
                    lanes.partner_lane[i] = partner;
                    lanes.partner_lane[partner] = static_cast<int>(i);
                }

                lanes.role[partner]         = LaneRole::HasPartner;
            } else {
                lanes.spot[i]            = initial_spot;
                lanes.steps_remaining[i] = total_steps;
                lanes.role[i]            = LaneRole::Independent;
                if constexpr (TrackWeight) lanes.survival_weight[i] = 1.0f;
                if constexpr (TrackMetadata) {
                    lanes.path_id[i] = next_path_id++;
                    lanes.partner_lane[i] = -1;
                }
            }
        }
    }

private:
    template <typename V, bool TrackMetadata, bool TrackWeight>
    static int find_available_partner(const LaneRegister<V, TrackMetadata, TrackWeight>& lanes,
                                      std::size_t exclude) {
        for (std::size_t j = 0; j < V::size(); ++j) {
            if (j == exclude) continue;
            if (lanes.role[j] == LaneRole::Independent &&
                lanes.steps_remaining[j] > 0) {
                return static_cast<int>(j);
            }
        }
        return -1;
    }
};

} // namespace simd_mc::refill
