#pragma once

#include <experimental/simd>

namespace simd_mc::detail {

// Stable independent Welford updates across a vector of paths.
template<class V>
inline void update_vector_moments(V value, double count,
                                  typename V::mask_type valid,
                                  V& mean, V& m2) {
    const V delta = value - mean;
    const V next = mean + delta / V(count);
    std::experimental::where(valid, m2) = m2 + delta * (value - next);
    std::experimental::where(valid, mean) = next;
}

} // namespace simd_mc::detail
