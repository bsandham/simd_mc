#pragma once

#include "../core/simd_compat.hpp"
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace simd_mc::barriers {

/// Discrete monitoring at the initial spot and every simulated time step.
class DoubleKnockOut {
    float lower_;
    float upper_;

    static bool finite(float x) {
        return (std::bit_cast<std::uint32_t>(x) & UINT32_C(0x7f800000)) !=
               UINT32_C(0x7f800000);
    }

public:
    static constexpr bool uses_uniforms = false;

    DoubleKnockOut(float lower, float upper) : lower_(lower), upper_(upper) {
        // Bit-based finiteness checks remain valid with -ffast-math.
        if (!finite(lower) || !finite(upper) || lower <= 0.0f || upper <= lower)
            throw std::invalid_argument("double knock-out requires finite positive ordered barriers");
    }

    [[nodiscard]] bool initially_alive(float spot) const {
        return spot > lower_ && spot < upper_;
    }

    template <typename V>
    [[nodiscard]] auto check(V, V spot_after, V, typename V::value_type,
                             typename V::mask_type prior_alive) const -> typename V::mask_type {
        return prior_alive && (spot_after > V(lower_)) && (spot_after < V(upper_));
    }
};

} // namespace simd_mc::barriers
