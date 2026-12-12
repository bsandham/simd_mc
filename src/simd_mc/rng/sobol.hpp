#pragma once

#include "../core/simd_compat.hpp"
#include <sobol/sobol.hpp>
#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace simd_mc::rng {
namespace detail {

// First W points of each dimension, with no heap allocation or float round-trip.
inline constexpr auto lane_words = [] {
    std::array<std::array<std::uint32_t, ::sobol::W>, 2> words{};
    for (unsigned d = 0; d < 2; ++d)
        for (unsigned i = 0; i < ::sobol::W; ++i)
            for (auto g = i ^ (i >> 1); g; g &= g - 1)
                words[d][i] ^= ::sobol::sobol_data::DIRECTIONS[d][std::countr_zero(g)];
    return words;
}();

inline ::sobol::UIntV points(unsigned d) noexcept {
    return ::sobol::UIntV(lane_words[d].data(), stdx::element_aligned);
}

} // namespace detail

/// One independently digitally shifted Sobol net per issued vector. An issued
/// vector can contain survivors and newly refilled paths at different time
/// steps. Giving every draw a fresh shift keeps the next shock independent of
/// past draws even when a survivor changes lanes.
template <typename V>
class Sobol {
    static_assert(std::is_same_v<V, ::sobol::FloatV>);

public:
    explicit Sobol(std::uint64_t seed = 42) : seed_(seed) {}

    [[nodiscard]] V next_uniform() noexcept {
        return uniform(detail::points(0), static_cast<std::uint32_t>(next_shift()));
    }

    [[nodiscard]] V next_normal() noexcept { return normal_pair<false>(); }

    [[nodiscard]] std::pair<V, V> next_normal_pair() noexcept { return normal_pair<true>(); }

private:
    [[nodiscard]] std::uint64_t next_shift() noexcept {
        // Key the SplitMix64 counter rather than using seed as a stream offset.
        counter_ += 0x9e3779b97f4a7c15ULL;
        auto x = counter_ ^ seed_;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static V uniform(::sobol::UIntV points, std::uint32_t shift) noexcept {
        // Center the 23-bit cells so Box-Muller never takes log(0).
        return ::sobol::uint_to_float01(points ^ ::sobol::UIntV(shift)) + V(0x1p-24f);
    }

    template <bool Pair>
    [[nodiscard]] auto normal_pair() noexcept {
        const auto shift = next_shift();
        using U = ::sobol::UIntV;
        return transform<Pair>(detail::points(0) ^ U(static_cast<std::uint32_t>(shift)),
                               detail::points(1) ^ U(static_cast<std::uint32_t>(shift >> 32)));
    }

public:
    /// Transform raw Sobol words from two dimensions, one path per lane.
    template<bool Pair = true>
    [[nodiscard, gnu::always_inline]] static auto transform(::sobol::UIntV radial, ::sobol::UIntV phase) noexcept {
        const V u1 = ::sobol::uint_to_float01(radial) + V(0x1p-24f);
        using U = ::sobol::UIntV;

        // The top bit selects the half turn. Fold the remaining 22 bits about
        // the quarter turn, retaining the half-cell offset in integer units.
        // On this interval cos(original phase) is sin(theta) with the half-turn
        // sign applied. Both outputs can share a single signed radius.
        const IntV half_turn = __builtin_bit_cast(IntV, phase & U(0x80000000u));
        const IntV cells = stdx::static_simd_cast<IntV>((phase >> 8) & U(0x007ffffeu));
        constexpr float radians_per_cell = 6.2831853071795864f * 0x1p-24f;
        const V theta = fast::int_to_float(IntV(0x003fffff) - cells) * V(radians_per_cell);
        const V theta2 = theta * theta;
        const V radius = simd_sqrt(V(-2.0f) * simd_log(u1));
        const V signed_radius = fast::int_as_float(fast::float_as_int(radius) ^ half_turn);

        // Chebyshev fits in theta² to the sine and cosine residuals
        // (sin(theta) - theta) / theta³ and (cos(theta) - 1) / theta².
        V odd(2.6347563914e-6f);
        odd = odd * theta2 - V(1.9822739488e-4f);
        odd = odd * theta2 + V(8.3332421351e-3f);
        odd = odd * theta2 - V(1.6666665964e-1f);
        const V first = signed_radius * (theta + theta * theta2 * odd);
        if constexpr (Pair) {
            V even(2.3476086600e-5f);
            even = even * theta2 - V(1.3868610769e-3f);
            even = even * theta2 + V(4.1665669160e-2f);
            even = even * theta2 - V(4.9999992313e-1f);
            return std::pair{first, signed_radius * (V(1.0f) + theta2 * even)};
        } else {
            return first;
        }
    }

private:
    std::uint64_t seed_;
    std::uint64_t counter_ = 0;
};

} // namespace simd_mc::rng
