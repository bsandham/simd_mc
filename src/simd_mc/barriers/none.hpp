#pragma once
#include "../core/simd_compat.hpp"

namespace simd_mc::barriers {

struct None {
    static constexpr bool uses_uniforms = false;
    [[nodiscard]] constexpr bool initially_alive(float) const { return true; }
    template <typename V>
    [[nodiscard]] auto check(V, V, V, typename V::value_type, typename V::mask_type prior_alive
    ) const -> typename V::mask_type {
        return prior_alive;
    }
};

} // namespace simd_mc::barriers
